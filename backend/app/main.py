"""HTTP + WebSocket API. Every route resolves the caller through Clerk (security.current_user)
and every query is scoped to that user id."""
import asyncio
import json
import os
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import func
from sqlmodel import delete, select, update

from . import bus, engine, llm, mcp, mcp_oauth, ops, rag, router, security, storage, telemetry
from .ops import rate_limit
from .config import TIERS, settings
from .db import (Agent, AgentBox, AgentMcp, Approval, Box, Chunk, Document, McpServer, Message, Room, RunLog, Task, User,
                 create_room,
                 ensure_user, forget_user, init_db, orchestrator, quick, reader, session, writer)
from .runtime import runtime
from .seed import seed_demo
from .tools import OPTIONAL

MAX_UPLOAD = 20 * 1024 * 1024
CALLBACK_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Atrium</title></head>
<body style="font-family:system-ui,sans-serif;display:grid;place-items:center;height:100vh;margin:0;background:#6a5cf0;color:#fff">
<div style="text-align:center"><h2>{title}</h2><p>{body}</p></div>
<script>try {{ window.opener && window.opener.postMessage("atrium-oauth-done", "*"); }} catch (e) {{}}
setTimeout(function () {{ window.close(); }}, 1500);</script></body></html>"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not settings.dev_auth and not settings.clerk_publishable_key:
        raise RuntimeError("Set ATRIUM_CLERK_PUBLISHABLE_KEY, or ATRIUM_DEV_AUTH=1 for local development.")
    security.encrypt("startup-check")  # fail now, not on first key save, if ATRIUM_SECRET_KEY is missing
    init_db()
    runtime.loop = asyncio.get_running_loop()
    listener = None
    if settings.redis_url:  # split mode: workers run missions; this process serves the API and live events
        await bus.connect(settings.redis_url)
        runtime.role = "web"
        listener = asyncio.get_running_loop().create_task(bus.listen(runtime.deliver))
    async with engine.open_checkpointer():
        if runtime.role == "single":
            resumed = runtime.resume_unfinished()  # missions interrupted by a restart carry on
            if resumed:
                print(f"Resuming {resumed} unfinished mission(s)")
        yield
        await runtime.idle_or_cancel()
    if listener:
        listener.cancel()
        await bus.close()
    telemetry.flush()


ops.init_sentry("web")
app = FastAPI(title="Atrium", lifespan=lifespan)


@app.get("/api/health")
async def health():
    """For the host's health check: the database answers, and Redis too when it is configured."""
    from sqlalchemy import text as sql

    try:
        with session() as s:
            s.exec(sql("SELECT 1"))
        if bus.enabled():
            await bus.redis.ping()
    except Exception as e:
        raise HTTPException(503, f"unhealthy: {type(e).__name__}")
    return {"ok": True, "mode": runtime.role}
app.add_middleware(CORSMiddleware, allow_origins=settings.allowed_origins.split(","), allow_methods=["*"], allow_headers=["*"])


def current_user(user: str = Depends(security.current_user)) -> str:
    ensure_user(user)
    return user


def owned(model, id_: str, user_id: str):
    with reader() as s:
        obj = s.get(model, id_)
    if not obj or obj.user_id != user_id:
        raise HTTPException(404, f"{model.__name__} not found")
    return obj


class RoomIn(BaseModel):
    name: str


class AgentIn(BaseModel):
    room_id: str | None = None  # required when creating; an agent cannot move rooms
    name: str | None = None
    role: str | None = None
    instructions: str | None = None
    tier: str | None = None
    model: str | None = None
    tools: list[str] | None = None
    parent_id: str | None = None
    box_ids: list[str] | None = None
    mcp_ids: list[str] | None = None  # MCP servers this agent may use


class McpIn(BaseModel):
    catalog_id: str | None = None     # add from the shelf, or:
    name: str | None = None
    url: str | None = None
    headers: dict[str, str] | None = None  # e.g. {"Authorization": "Bearer ..."}


class BoxIn(BaseModel):
    name: str
    description: str = ""


class ChatIn(BaseModel):
    room_id: str | None = None   # with no agent_id: talk to this room's orchestrator
    agent_id: str | None = None
    content: str


class DecisionIn(BaseModel):
    approve: bool
    note: str = ""


class McpPatch(BaseModel):
    require_approval: bool


class FeedbackIn(BaseModel):
    value: int  # 1 = good, 0 = bad


class SettingsIn(BaseModel):
    openrouter_key: str | None = None   # "" removes the saved key
    tier_fast: str | None = None
    tier_balanced: str | None = None
    tier_smart: str | None = None
    judge_enabled: bool | None = None
    router_mode: str | None = None
    explore_rate: float | None = None


def _settings_view(user: User) -> dict:
    """What the client may see. The API key itself never leaves the server."""
    return {"has_key": bool(user.openrouter_key), "key_hint": user.key_hint,
            "tiers": {t: getattr(user, f"tier_{t}") or settings.default_tiers[t] for t in TIERS},
            "judge_enabled": user.judge_enabled, "router_mode": user.router_mode, "explore_rate": user.explore_rate}


def _apply(agent: Agent, data: AgentIn, user_id: str, new: bool = False) -> None:
    """Create or update an agent and its box / tool-server grants: checks first (reads), then every
    change in one pipelined transaction."""
    fields = data.model_dump(exclude_unset=True, exclude={"box_ids", "mcp_ids", "room_id"})
    if fields.get("tier") and fields["tier"] not in ("auto", *TIERS):
        raise HTTPException(422, "tier must be auto, fast, balanced or smart")
    with reader() as s:
        if "parent_id" in fields and fields["parent_id"]:
            seen, cur = {agent.id}, s.get(Agent, fields["parent_id"])
            if not cur or cur.user_id != user_id or cur.room_id != agent.room_id or cur.is_orchestrator:
                fields["parent_id"] = None  # reporting to the orchestrator is the default, stored as None
            while cur and not cur.is_orchestrator:  # walk up: refuse reporting cycles
                if cur.id in seen:
                    raise HTTPException(422, "that would create a reporting cycle")
                seen.add(cur.id)
                cur = s.get(Agent, cur.parent_id) if cur.parent_id else None
        boxes = set(s.exec(select(Box.id).where(Box.user_id == user_id)).all()) if data.box_ids is not None else set()
        servers = set(s.exec(select(McpServer.id).where(McpServer.user_id == user_id)).all()) if data.mcp_ids is not None else set()
    for k, v in fields.items():
        setattr(agent, k, v or None if k in ("model", "parent_id") else v)
    with writer() as s:
        if new:
            s.add(agent)
        elif fields:
            s.exec(update(Agent).where(Agent.id == agent.id).values({k: getattr(agent, k) for k in fields}).execution_options(synchronize_session=False))
        if data.box_ids is not None:
            s.exec(delete(AgentBox).where(AgentBox.agent_id == agent.id).execution_options(synchronize_session=False))
            s.add_all([AgentBox(agent_id=agent.id, box_id=b) for b in set(data.box_ids) & boxes])
        if data.mcp_ids is not None:
            s.exec(delete(AgentMcp).where(AgentMcp.agent_id == agent.id).execution_options(synchronize_session=False))
            s.add_all([AgentMcp(agent_id=agent.id, server_id=m) for m in set(data.mcp_ids) & servers])


def room_of(room_id: str | None, user: str) -> Room:
    """The requested room, or the user's first room when none is named."""
    return owned(Room, room_id, user) if room_id else ensure_user(user)


@app.get("/api/rooms")
async def list_rooms(user: str = Depends(current_user)):
    rooms, counts = await asyncio.gather(
        _read(lambda s: s.exec(select(Room).where(Room.user_id == user).order_by(Room.created_at)).all()),
        _read(lambda s: dict(s.exec(select(Agent.room_id, func.count()).where(Agent.user_id == user).group_by(Agent.room_id)).all())),
    )
    return [{**r.model_dump(mode="json"), "agents": counts.get(r.id, 0)} for r in rooms]


@app.post("/api/rooms")
def new_room(data: RoomIn, user: str = Depends(current_user)):
    if not data.name.strip():
        raise HTTPException(422, "name is required")
    return create_room(user, data.name.strip())


@app.patch("/api/rooms/{room_id}")
def rename_room(room_id: str, data: RoomIn, user: str = Depends(current_user)):
    room = owned(Room, room_id, user)
    room.name = data.name.strip() or room.name
    with quick() as s:
        s.exec(update(Room).where(Room.id == room_id).values(name=room.name))
    return room


@app.delete("/api/rooms/{room_id}")
def delete_room(room_id: str, user: str = Depends(current_user)):
    """Deletes the room's agents, tasks and conversation. Knowledge boxes are account-wide and stay."""
    owned(Room, room_id, user)
    with reader() as s:
        if s.exec(select(func.count()).select_from(Room).where(Room.user_id == user)).one() <= 1:
            raise HTTPException(422, "you need at least one room")
    in_room = select(Agent.id).where(Agent.room_id == room_id).scalar_subquery()
    with writer() as s:
        s.exec(delete(AgentBox).where(AgentBox.agent_id.in_(in_room)).execution_options(synchronize_session=False))
        s.exec(delete(AgentMcp).where(AgentMcp.agent_id.in_(in_room)).execution_options(synchronize_session=False))
        for model in (Message, Task, Approval, Agent):
            s.exec(delete(model).where(model.room_id == room_id).execution_options(synchronize_session=False))
        s.exec(delete(Room).where(Room.id == room_id).execution_options(synchronize_session=False))
    forget_user(user)  # it may have been the user's first room
    return {"ok": True}


async def _read(query):
    """Run one read in a worker thread on its own connection, so several can run at the same time:
    the page waits for the slowest read instead of the sum of all of them."""
    def work():
        with reader() as s:
            return query(s)
    return await asyncio.to_thread(work)


@app.get("/api/state")
async def state(room_id: str | None = None, user: str = Depends(current_user)):
    rid = room_id or ensure_user(user).id
    (room, agents, boxes, docs, links, grants, servers, approvals, tasks, msgs, me) = await asyncio.gather(
        _read(lambda s: s.get(Room, rid)),
        _read(lambda s: s.exec(select(Agent).where(Agent.room_id == rid).order_by(Agent.created_at)).all()),
        _read(lambda s: s.exec(select(Box).where(Box.user_id == user)).all()),
        _read(lambda s: s.exec(select(Document).where(Document.user_id == user)).all()),
        _read(lambda s: s.exec(select(AgentBox).join(Agent, Agent.id == AgentBox.agent_id).where(Agent.room_id == rid)).all()),
        _read(lambda s: s.exec(select(AgentMcp).join(Agent, Agent.id == AgentMcp.agent_id).where(Agent.room_id == rid)).all()),
        _read(lambda s: s.exec(select(McpServer).where(McpServer.user_id == user).order_by(McpServer.created_at)).all()),
        _read(lambda s: s.exec(select(Approval).where(Approval.room_id == rid, Approval.status == "pending")
                               .order_by(Approval.created_at)).all()),
        _read(lambda s: s.exec(select(Task).where(Task.room_id == rid).order_by(Task.created_at.desc()).limit(100)).all()),
        _read(lambda s: s.exec(select(Message).where(Message.room_id == rid).order_by(Message.created_at.desc()).limit(200)).all()),
        _read(lambda s: s.get(User, user)),
    )
    if not room or room.user_id != user:  # checked after the parallel reads; nothing is returned before it
        raise HTTPException(404, "Room not found")
    idle = {"state": "idle", "detail": "", "peer": None}
    live = await bus.get_states([a.id for a in agents]) if bus.enabled() else runtime.states  # workers' states via Redis
    return {
        "room": room.model_dump(mode="json"),
        "agents": [{**a.model_dump(mode="json"), **live.get(a.id, idle),
                    "box_ids": [l.box_id for l in links if l.agent_id == a.id],
                    "mcp_ids": [g.server_id for g in grants if g.agent_id == a.id]} for a in agents],
        "mcp_servers": [_server_view(x) for x in servers],
        "approvals": [a.model_dump(mode="json") for a in approvals],
        "boxes": [{**b.model_dump(), "documents": [d.model_dump(mode="json") for d in docs if d.box_id == b.id]} for b in boxes],
        "tasks": [t.model_dump(mode="json") for t in tasks],
        "messages": [m.model_dump(mode="json") for m in reversed(msgs)],
        "settings": _settings_view(me),
        "config": {"langfuse": telemetry.ENABLED, "optional_tools": OPTIONAL, "embedding_model": settings.embedding_model},
    }


@app.post("/api/agents")
def create_agent(data: AgentIn, user: str = Depends(current_user)):
    if not data.name:
        raise HTTPException(422, "name is required")
    agent = Agent(user_id=user, room_id=room_of(data.room_id, user).id, name=data.name)
    _apply(agent, data, user, new=True)
    return agent


@app.patch("/api/agents/{agent_id}")
def update_agent(agent_id: str, data: AgentIn, user: str = Depends(current_user)):
    agent = owned(Agent, agent_id, user)
    _apply(agent, data, user)
    return agent


@app.delete("/api/agents/{agent_id}")
def delete_agent(agent_id: str, user: str = Depends(current_user)):
    agent = owned(Agent, agent_id, user)
    if agent.is_orchestrator:
        raise HTTPException(422, "the orchestrator cannot be deleted")
    with writer() as s:
        s.exec(update(Agent).where(Agent.parent_id == agent_id).values(parent_id=agent.parent_id).execution_options(synchronize_session=False))  # its reports move up
        s.exec(delete(AgentBox).where(AgentBox.agent_id == agent_id).execution_options(synchronize_session=False))
        s.exec(delete(AgentMcp).where(AgentMcp.agent_id == agent_id).execution_options(synchronize_session=False))
        s.exec(delete(Agent).where(Agent.id == agent_id).execution_options(synchronize_session=False))
    return {"ok": True}


@app.post("/api/boxes")
def create_box(data: BoxIn, user: str = Depends(current_user)):
    box = Box(user_id=user, name=data.name, description=data.description)
    with quick() as s:
        s.add(box)
        s.commit()
    return box


@app.delete("/api/boxes/{box_id}")
async def delete_box(box_id: str, user: str = Depends(current_user)):
    owned(Box, box_id, user)
    files = await _read(lambda s: list(s.exec(select(Document.filename).where(Document.box_id == box_id)).all()))
    await storage.delete_box(user, box_id, files)

    def remove():
        with writer() as s:
            for model in (Chunk, Document, AgentBox):
                s.exec(delete(model).where(model.box_id == box_id).execution_options(synchronize_session=False))
            s.exec(delete(Box).where(Box.id == box_id).execution_options(synchronize_session=False))
    await asyncio.to_thread(remove)
    return {"ok": True}


@app.post("/api/boxes/{box_id}/files", dependencies=[Depends(rate_limit("upload", 30, 3600))])
async def upload(box_id: str, file: UploadFile, user: str = Depends(current_user)):
    owned(Box, box_id, user)
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "file is larger than 20 MB")
    try:
        key = "" if settings.embedding_model == "local" else llm.creds(user).key
        return await rag.ingest(key, user, box_id, file.filename or "upload.txt", data)
    except (ValueError, llm.MissingKey) as e:
        raise HTTPException(422, str(e))
    except httpx.HTTPError as e:
        raise HTTPException(502, f"Embedding request to OpenRouter failed: {e}")


@app.post("/api/agents/{agent_id}/new-conversation")
async def new_conversation(agent_id: str, user: str = Depends(current_user)):
    return runtime.new_conversation(owned(Agent, agent_id, user))


@app.post("/api/chat", dependencies=[Depends(rate_limit("chat", lambda: settings.chat_per_minute, 60))])
async def chat(data: ChatIn, user: str = Depends(current_user)):
    agent = owned(Agent, data.agent_id, user) if data.agent_id else orchestrator(room_of(data.room_id, user).id)
    return await runtime.chat(agent, data.content)


@app.post("/api/tasks/{task_id}/retry")
async def retry_task(task_id: str, user: str = Depends(current_user)):
    task = owned(Task, task_id, user)
    with session() as s:
        failed_child = s.exec(select(Task).where(Task.parent_id == task_id, Task.status == "failed")).first()
    if task.status not in ("failed", "paused") and not failed_child:  # a mission can finish "done" while reporting a failed subtask
        raise HTTPException(422, "nothing failed here to retry")
    return {"restarted": runtime.retry(task)}


@app.post("/api/messages/{message_id}/feedback")
def feedback(message_id: str, data: FeedbackIn, user: str = Depends(current_user)):
    msg = owned(Message, message_id, user)
    telemetry.score(msg.trace_id, "user_feedback", float(data.value))
    return {"ok": True, "recorded": bool(telemetry.ENABLED and msg.trace_id)}


@app.post("/api/demo")
async def demo(room_id: str | None = None, user: str = Depends(current_user)):
    room = room_of(room_id, user)
    try:
        key = "" if settings.embedding_model == "local" else llm.creds(user).key
        return {"created": await seed_demo(user, room.id, key)}
    except llm.MissingKey as e:
        raise HTTPException(422, str(e))


@app.get("/api/mcp/catalog")
def mcp_catalog(user: str = Depends(current_user)):
    return mcp.CATALOG


@app.get("/api/mcp/registry")
async def mcp_registry(q: str = "", user: str = Depends(current_user)):
    """Search the official MCP Registry (hosted servers only). Results are unvetted community listings."""
    try:
        return await mcp.search_registry(q)
    except httpx.HTTPError as e:
        raise HTTPException(502, f"The MCP Registry could not be reached: {e}")


@app.get("/api/mcp")
def mcp_servers(user: str = Depends(current_user)):
    with session() as s:
        servers = s.exec(select(McpServer).where(McpServer.user_id == user).order_by(McpServer.created_at)).all()
    return [_server_view(x) for x in servers]


def _server_view(server: McpServer) -> dict:
    """Header values (API keys) never leave the server; only their names are shown."""
    return {"id": server.id, "name": server.name, "url": server.url, "catalog_id": server.catalog_id,
            "header_names": server.header_names, "require_approval": server.require_approval,
            "oauth_status": server.oauth_status}


@app.post("/api/mcp")
async def add_mcp_server(data: McpIn, user: str = Depends(current_user), _=Depends(rate_limit("mcp", 20, 3600))):
    """Add a server from the shelf (catalog_id) or by URL. It is connected to first, so a server that
    does not work is never saved."""
    if data.catalog_id:
        item = next((c for c in mcp.CATALOG if c["id"] == data.catalog_id), None)
        if not item:
            raise HTTPException(404, "not on the shelf")
        name, url = item["name"], item["url"]
    else:
        name, url = (data.name or "").strip(), data.url or ""
        if not name:
            raise HTTPException(422, "name is required")
    headers = {k.strip(): v.strip() for k, v in (data.headers or {}).items() if k.strip() and v.strip()}
    try:
        url = mcp.check_url(url)
    except mcp.McpError as e:
        raise HTTPException(422, str(e))
    # Shelf servers only read (search); anything added by URL might act, so it asks first by default.
    server = McpServer(user_id=user, name=name, url=url, catalog_id=data.catalog_id, require_approval=not data.catalog_id,
                       headers=security.encrypt(json.dumps(headers)) if headers else "", header_names=sorted(headers))
    try:
        tools = await mcp.fetch_tools(server, fresh=True)
    except mcp.McpError as e:
        # A server that answers with an OAuth challenge is saved as "needs sign-in": the user signs in next.
        if headers or not await mcp_oauth.wants_oauth(server.url):
            raise HTTPException(422, str(e))
        server.oauth_status, tools = "needs_sign_in", []
    with session() as s:
        s.add(server)
        s.commit()
    return {**_server_view(server), "tools": [t.name for t in tools]}


@app.post("/api/mcp/{server_id}/connect")
async def sign_in_mcp_server(server_id: str, user: str = Depends(current_user), _=Depends(rate_limit("oauth", 10, 600))):
    """Start the OAuth sign-in for a server. Returns the provider's sign-in URL for the browser to open."""
    server = owned(McpServer, server_id, user)
    if not server.oauth_status:
        raise HTTPException(422, "this server does not use sign-in")
    try:
        url = await mcp_oauth.start_sign_in(server, lambda auth: mcp.connect_with(server, auth))
    except Exception as e:
        raise HTTPException(502, f"Could not start signing in to {server.name}: {type(e).__name__}: {str(e)[:200]}")
    return {"authorize_url": url}


@app.get("/api/mcp/oauth/callback", response_class=HTMLResponse)
def mcp_oauth_callback(code: str = "", state: str = "", error: str = ""):
    """Where the provider sends the browser back after sign-in. Unauthenticated by necessity: the random
    state value ties it to the sign-in that started it, and an unknown state does nothing."""
    if error:
        return CALLBACK_PAGE.format(title="Sign-in was cancelled", body=f"The provider said: {error[:100]}. You can close this window.")
    if not code or not mcp_oauth.finish_sign_in(code, state):
        return CALLBACK_PAGE.format(title="This sign-in has expired", body="Start it again from Settings. You can close this window.")
    return CALLBACK_PAGE.format(title="Signed in", body="Your agents can now use this server. You can close this window.")


@app.patch("/api/mcp/{server_id}")
def update_mcp_server(server_id: str, data: McpPatch, user: str = Depends(current_user)):
    server = owned(McpServer, server_id, user)
    server.require_approval = data.require_approval
    with session() as s:
        s.merge(server)
        s.commit()
    mcp.forget(server_id)  # cached tools carry the old setting
    return _server_view(server)


@app.post("/api/approvals/{approval_id}")
async def decide_approval(approval_id: str, data: DecisionIn, user: str = Depends(current_user)):
    approval = owned(Approval, approval_id, user)
    if approval.status != "pending":
        raise HTTPException(422, f"already {approval.status}")
    runtime.decide(approval, data.approve, data.note.strip())
    return {"ok": True}


@app.post("/api/mcp/{server_id}/test")
async def test_mcp_server(server_id: str, user: str = Depends(current_user)):
    server = owned(McpServer, server_id, user)
    try:
        return {"tools": [{"name": t.name, "description": (t.description or "")[:200]}
                          for t in await mcp.fetch_tools(server, fresh=True)]}
    except mcp.McpError as e:
        raise HTTPException(502, str(e))


@app.delete("/api/mcp/{server_id}")
def delete_mcp_server(server_id: str, user: str = Depends(current_user)):
    owned(McpServer, server_id, user)
    with session() as s:
        s.exec(delete(AgentMcp).where(AgentMcp.server_id == server_id))
        s.delete(s.get(McpServer, server_id))
        s.commit()
    mcp.forget(server_id)
    return {"ok": True}


@app.get("/api/public")
def public_config():
    """Unauthenticated: what the login screen needs. The Clerk publishable key is public by design."""
    # Dev auth wins: the backend ignores tokens then, so the page must not ask for a login either.
    key = "" if settings.dev_auth else settings.clerk_publishable_key
    return {"clerk_publishable_key": key, "dev_auth": settings.dev_auth}


@app.put("/api/settings")
async def save_settings(data: SettingsIn, user: str = Depends(current_user), _=Depends(rate_limit("settings", 30, 60))):
    fields = data.model_dump(exclude_unset=True)
    if fields.get("router_mode") and fields["router_mode"] not in ("heuristic", "learned"):
        raise HTTPException(422, "router_mode must be heuristic or learned")
    if "explore_rate" in fields and not 0 <= fields["explore_rate"] <= 0.5:
        raise HTTPException(422, "explore_rate must be between 0 and 0.5")
    key = fields.pop("openrouter_key", None)
    if key and not await llm.check_key(key.strip()):
        raise HTTPException(422, "OpenRouter did not accept that key.")
    with session() as s:
        me = s.get(User, user)
        if key is not None:
            key = key.strip()
            me.openrouter_key = security.encrypt(key) if key else ""
            me.key_hint = key[-4:] if key else ""
        for k, v in fields.items():
            setattr(me, k, (v or None) if k.startswith("tier_") else v)
        s.add(me)
        s.commit()
        return _settings_view(me)


@app.get("/api/models")
async def models(user: str = Depends(current_user)):
    """Tool-capable OpenRouter models with prices per million tokens, for the tier pickers."""
    return [{"id": m["id"], "name": m["name"], "input": float(m["pricing"]["prompt"]) * 1e6,
             "output": float(m["pricing"]["completion"]) * 1e6}
            for m in (await llm.models()).values() if "tools" in (m.get("supported_parameters") or [])]


@app.get("/api/router")
def router_stats(user: str = Depends(current_user)):
    """Spend and judged quality, split by tier and by how each run was routed."""
    def grouped(col):
        with session() as s:
            rows = s.exec(select(col, func.count(), func.count(RunLog.score), func.avg(RunLog.score),
                                 func.avg(RunLog.cost), func.sum(RunLog.cost))
                          .where(RunLog.user_id == user).group_by(col)).all()
        return [{"key": k, "runs": n, "judged": j, "avg_score": sc, "avg_cost": c, "total_cost": t}
                for k, n, j, sc, c, t in rows]
    model = router.load(user)
    return {"by_tier": grouped(RunLog.tier), "by_router": grouped(RunLog.routed_by),
            "trained_tiers": {t: m.get("n", 0) for t, m in model.items()},
            "usable": router.learned(model, "probe") is not None, "min_samples": router.MIN_SAMPLES}


@app.post("/api/router/train")
def router_train(user: str = Depends(current_user)):
    return router.train(user)


@app.websocket("/api/ws")
async def ws(socket: WebSocket, token: str | None = None, user: str | None = None):
    try:  # browsers cannot set headers on a WebSocket, so the session token travels as a query param
        user = await asyncio.to_thread(security.authenticate, token, user)
    except HTTPException:
        await socket.close(code=4401)
        return
    await socket.accept()
    runtime.sockets.setdefault(user, set()).add(socket)
    try:
        while True:
            await socket.receive_text()
    except WebSocketDisconnect:
        runtime.sockets[user].discard(socket)


class UiFiles(StaticFiles):
    """The built UI. index.html is re-checked on every load, so a deploy reaches users at once; the files
    under /assets have content hashes in their names, so browsers may keep them forever."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        if path.replace("\\", "/").startswith("assets/"):  # Starlette uses the OS separator (backslash on Windows)
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        else:
            response.headers["Cache-Control"] = "no-cache"
        return response


_dist = os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "dist")
if os.path.isdir(_dist):  # production: serve the built UI from the same origin
    app.mount("/", UiFiles(directory=_dist, html=True), name="ui")
