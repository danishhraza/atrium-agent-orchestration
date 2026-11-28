"""Deterministic checks of the platform mechanics, run against a scripted LLM (tests/fake_llm.py).

These guard invariants that must never depend on model behaviour: knowledge-box isolation, task
lifecycle, handoff limits, auth, key handling. Model *quality* is measured separately in evals/.
"""
import asyncio
import random

import httpx
import re
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlmodel import select

from app import engine, llm, rag, router, security
from app.config import settings
from app.db import Agent, Message, Room, RunLog, Task, User, create_room, ensure_user, orchestrator, session
from app.main import app
from app.runtime import runtime
from app.seed import seed_demo
from app.tools import Ctx, calculator, delegate_task, message_agent, web_fetch
from evals.router_bench import evaluate
from tests import fake_llm

KEY = "sk-or-test"


def give_key(user: str, judge: bool = False) -> None:
    ensure_user(user)
    with session() as s:
        me = s.get(User, user)
        me.openrouter_key, me.judge_enabled, me.explore_rate = security.encrypt(KEY), judge, 0.0
        s.add(me)
        s.commit()


async def team(user: str, judge: bool = False) -> dict[str, Agent]:
    give_key(user, judge)
    await seed_demo(user, ensure_user(user).id, KEY)
    with session() as s:
        return {a.name: a for a in s.exec(select(Agent).where(Agent.user_id == user)).all()}


def tasks_of(user: str) -> list[Task]:
    with session() as s:
        return list(s.exec(select(Task).where(Task.user_id == user)).all())


# ------------------------------ knowledge isolation ------------------------------

async def test_knowledge_boxes_are_isolated_per_agent():
    t = await team("u-rag")
    query = "Redwood Robotics Lena Fischer workflow automation"

    west_hits = await rag.search(KEY, t["Wren"].id, query)
    assert west_hits[0]["box"] == "Call List West"

    east_hits = await rag.search(KEY, t["Eli"].id, query)
    assert all(h["box"] != "Call List West" for h in east_hits)
    assert not any("Redwood" in h["text"] for h in east_hits)

    assert await rag.search(KEY, t["Jarvis"].id, query) == []  # the orchestrator is assigned no boxes


# ------------------------------ teamwork ------------------------------

async def test_orchestrator_delegates_then_reports_back():
    t = await team("u-mission")
    reply = await runtime.chat(t["Jarvis"], "Draft outreach for the East region call list prospects")
    assert "Delegated to Eli" in reply.content
    await runtime.idle()

    mission, sub = sorted(tasks_of("u-mission"), key=lambda x: x.parent_id is not None)
    assert (mission.status, sub.status) == ("done", "done")
    assert sub.assignee_id == t["Eli"].id and sub.parent_id == mission.id
    assert "Northwind" in sub.result  # Eli answered from the East call list

    with session() as s:
        kinds = [m.kind for m in s.exec(select(Message).where(Message.user_id == "u-mission").order_by(Message.created_at)).all()]
        logs = s.exec(select(RunLog).where(RunLog.user_id == "u-mission")).all()
    assert kinds == ["chat", "delegate", "chat", "result", "report"]
    assert sorted(l.mode for l in logs) == ["chat", "synthesize", "task"]  # every run is costed
    assert all(l.cost > 0 for l in logs)
    assert all(st["state"] == "idle" for st in runtime.states.values())


async def test_lead_delegates_to_its_own_reports():
    t = await team("u-lead")
    await runtime.chat(t["Morgan"], "West region call list outreach prospects")
    await runtime.idle()
    mission, sub = sorted(tasks_of("u-lead"), key=lambda x: x.parent_id is not None)
    assert mission.assignee_id == t["Morgan"].id and mission.status == "done"
    assert sub.assignee_id == t["Wren"].id and sub.created_by == t["Morgan"].id


async def test_handoff_moves_the_task_to_a_new_owner(monkeypatch):
    t = await team("u-handoff")
    default = fake_llm.respond

    def scripted(messages, tool_names):
        if "You are Quinn" in messages[0]["content"] and messages[-1]["role"] == "user":
            return fake_llm.call("handoff_task", agent="Eli", notes="This is an East prospect question.")
        return default(messages, tool_names)

    monkeypatch.setattr(fake_llm, "respond", scripted)
    task = Task(user_id="u-handoff", room_id=t["Quinn"].room_id, title="Who is the contact at Harbor Logistics?",
                assignee_id=t["Quinn"].id)
    runtime.save_task(task)
    await runtime.drive(task.id, {"root": task.id, "status": {task.id: "pending"}})
    await runtime.idle()

    done = tasks_of("u-handoff")[0]
    assert (done.status, done.assignee_id, done.handoffs) == ("done", t["Eli"].id, 1)
    assert "Sam Okafor" in done.result
    assert "[Handoff from Quinn]" in done.brief


async def test_consult_returns_the_teammates_answer_and_bills_the_asker():
    t = await team("u-consult")
    ctx = Ctx(rt=runtime, creds=llm.creds("u-consult"), agent=t["Quinn"], text="", mode="chat")
    answer = await message_agent(ctx, agent="Wren", message="Which prospect needs SSO and an uptime SLA?")
    assert "Pacific Solar" in answer
    assert ctx.usage["cost"] == pytest.approx(0.002)  # Wren's two turns, charged to Quinn's run
    with session() as s:
        kinds = {m.kind for m in s.exec(select(Message).where(Message.user_id == "u-consult")).all()}
    assert kinds == {"consult", "reply"}


async def test_finished_tasks_are_judged_and_scored():
    t = await team("u-judge", judge=True)
    await runtime.chat(t["Jarvis"], "Draft outreach for the East region call list prospects")
    await runtime.idle()
    with session() as s:
        scores = {l.mode: l.score for l in s.exec(select(RunLog).where(RunLog.user_id == "u-judge")).all()}
    assert scores == {"chat": None, "task": 0.9, "synthesize": 0.9}


async def test_failure_pauses_the_mission_and_retry_continues_it(monkeypatch):
    t = await team("u-retry")
    broken = {"on": True}
    default = fake_llm.respond

    def flaky(messages, tool_names):
        if "You are Eli" in messages[0]["content"] and broken["on"]:
            raise RuntimeError("402: would exceed your available credits")
        return default(messages, tool_names)

    monkeypatch.setattr(fake_llm, "respond", flaky)
    await runtime.chat(t["Jarvis"], "Draft outreach for the East region call list prospects")
    await runtime.idle()
    mission, sub = sorted(tasks_of("u-retry"), key=lambda x: x.parent_id is not None)
    assert sub.status == "failed" and "enough credit" in sub.result
    assert mission.status == "paused" and mission.result.startswith("Paused")
    with session() as s:
        report = s.exec(select(Message).where(Message.task_id == mission.id, Message.kind == "report")).one()
    assert "Retry" in report.content and "enough credit" in report.content

    broken["on"] = False
    # An in-process client on this test's event loop, so the retry it starts keeps running afterwards.
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        resp = await client.post(f"/api/tasks/{mission.id}/retry", headers={"X-User": "u-retry"})
        assert resp.json() == {"restarted": 1}
        await runtime.idle()
    c = TestClient(app)

    mission, sub = sorted(tasks_of("u-retry"), key=lambda x: x.parent_id is not None)
    assert (mission.status, sub.status) == ("done", "done")
    assert "Northwind" in sub.result and "Northwind" in mission.result  # the report was rewritten from the new result
    assert len(tasks_of("u-retry")) == 2                                 # same tasks resumed, nothing re-delegated
    assert c.post(f"/api/tasks/{sub.id}/retry", headers={"X-User": "u-retry"}).status_code == 422


# ------------------------------ the LangGraph engine ------------------------------

def _model_calls(agent_name: str) -> int:
    return sum(1 for system, _ in fake_llm.FakeChat.calls if re.match(rf"You are {agent_name}[,.]", system))


async def test_resume_continues_inside_a_task_without_redoing_finished_steps(monkeypatch):
    """Eli searches the knowledge box (step 1), then fails writing the answer (step 2).
    On retry, Eli continues at step 2: the search is not run again."""
    t = await team("u-midrun")
    searches = []
    real_search = rag.search

    async def counting_search(*args, **kwargs):
        searches.append(1)
        return await real_search(*args, **kwargs)

    monkeypatch.setattr(rag, "search", counting_search)
    broken = {"on": True}
    default = fake_llm.respond

    def fail_on_second_step(messages, tool_names):
        tool_results = any(m["role"] == "tool" for m in messages)
        if "You are Eli" in messages[0]["content"] and tool_results and broken["on"]:
            raise RuntimeError("model provider error")  # not transient: the mission pauses
        return default(messages, tool_names)

    monkeypatch.setattr(fake_llm, "respond", fail_on_second_step)
    await runtime.chat(t["Jarvis"], "Draft outreach for the East region call list prospects")
    await runtime.idle()
    mission = next(x for x in tasks_of("u-midrun") if x.parent_id is None)
    assert mission.status == "paused"
    assert (len(searches), _model_calls("Eli")) == (1, 1)  # step 1 ran; step 2 raised before being recorded

    broken["on"] = False
    runtime.retry(mission)
    await runtime.idle()
    mission, sub = sorted(tasks_of("u-midrun"), key=lambda x: x.parent_id is not None)
    assert (mission.status, sub.status) == ("done", "done")
    assert len(searches) == 1          # the finished tool call was not repeated
    assert _model_calls("Eli") == 2    # one call before the failure, one to finish: not a fresh run
    assert "Northwind" in sub.result


async def test_parallel_tasks_that_finished_are_kept_when_a_sibling_fails(monkeypatch):
    t = await team("u-parallel")
    default = fake_llm.respond
    broken = {"on": True}

    def two_delegations(messages, tool_names):
        system = messages[0]["content"]
        if system.startswith("You are Jarvis,") and "delegate_task" in tool_names and messages[-1]["role"] == "user":
            ids = dict(re.findall(r"^- (\w+) \(id: (\w+)\)", system, re.M))
            return {"tool_calls": [("delegate_task", {"agent": ids["Quinn"], "title": "Price", "brief": "Growth plan price"}),
                                   ("delegate_task", {"agent": ids["Wren"], "title": "West", "brief": "West region call list"})]}
        if system.startswith("You are Wren,") and broken["on"]:
            raise RuntimeError("model provider error")
        return default(messages, tool_names)

    async def wren_fails_after_quinn_finishes(messages):
        if messages[0]["content"].startswith("You are Wren,") and broken["on"]:
            for _ in range(200):
                if any(x.title == "Price" and x.status == "done" for x in tasks_of("u-parallel")):
                    return
                await asyncio.sleep(0.01)

    monkeypatch.setattr(fake_llm, "respond", two_delegations)
    monkeypatch.setattr(fake_llm, "before", wren_fails_after_quinn_finishes)
    await runtime.chat(t["Jarvis"], "Two things please")
    await runtime.idle()
    quinn_calls = _model_calls("Quinn")
    by_title = {x.title: x for x in tasks_of("u-parallel")}
    assert by_title["Price"].status == "done" and by_title["West"].status == "failed"

    broken["on"] = False
    runtime.retry(by_title["West"])
    await runtime.idle()
    by_title = {x.title: x for x in tasks_of("u-parallel")}
    assert all(x.status == "done" for x in by_title.values())
    assert _model_calls("Quinn") == quinn_calls  # Quinn's finished task was not run again


async def test_transient_errors_are_retried_automatically(monkeypatch):
    import httpx
    import openai

    t = await team("u-transient")
    default = fake_llm.respond
    failures = {"left": 1}

    def blip(messages, tool_names):
        if "You are Eli" in messages[0]["content"] and failures["left"]:
            failures["left"] -= 1
            raise openai.APIConnectionError(request=httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions"))
        return default(messages, tool_names)

    monkeypatch.setattr(fake_llm, "respond", blip)
    await runtime.chat(t["Jarvis"], "Draft outreach for the East region call list prospects")
    await runtime.idle()
    assert all(x.status == "done" for x in tasks_of("u-transient"))  # no Retry press needed


async def test_missions_survive_a_restart_with_a_durable_checkpointer(monkeypatch, tmp_path):
    """Checkpoints written to disk by one 'server process' are picked up by the next one."""
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    t = await team("u-restart")
    default = fake_llm.respond
    broken = {"on": True}

    def down(messages, tool_names):
        if "You are Eli" in messages[0]["content"] and broken["on"]:
            raise RuntimeError("provider down")
        return default(messages, tool_names)

    monkeypatch.setattr(fake_llm, "respond", down)
    path = str(tmp_path / "checkpoints.sqlite")
    async with AsyncSqliteSaver.from_conn_string(path) as saver:        # first server process
        monkeypatch.setattr(engine, "checkpointer", saver)
        engine._mission_graphs.clear()
        await runtime.chat(t["Jarvis"], "Draft outreach for the East region call list prospects")
        await runtime.idle()
    mission = next(x for x in tasks_of("u-restart") if x.parent_id is None)
    assert mission.status == "paused"
    jarvis_calls = _model_calls("Jarvis")

    broken["on"] = False
    async with AsyncSqliteSaver.from_conn_string(path) as saver:        # after a restart
        monkeypatch.setattr(engine, "checkpointer", saver)
        engine._mission_graphs.clear()
        snapshot = await engine.mission_graph().aget_state(engine.mission_config(mission.id))
        assert snapshot.next == ("run_task",)                           # it knows exactly where it stopped
        runtime.retry(mission)
        await runtime.idle()
    assert all(x.status == "done" for x in tasks_of("u-restart"))
    assert _model_calls("Jarvis") == jarvis_calls + 1                   # only the final synthesis was new


async def test_missions_from_before_the_engine_are_rebuilt_from_task_rows():
    """A mission with no checkpoint (created by the previous runtime) still resumes on retry."""
    t = await team("u-legacy")
    mission = Task(user_id="u-legacy", room_id=t["Jarvis"].room_id, title="Old mission",
                   brief="East region call list outreach", assignee_id=t["Jarvis"].id, status="failed")
    runtime.save_task(mission)
    sub = Task(user_id="u-legacy", room_id=t["Jarvis"].room_id, title="East outreach", brief="East region call list",
               assignee_id=t["Eli"].id, created_by=t["Jarvis"].id, parent_id=mission.id, status="failed")
    runtime.save_task(sub)
    runtime.retry(sub)
    await runtime.idle()
    mission, sub = sorted(tasks_of("u-legacy"), key=lambda x: x.parent_id is not None)
    assert (mission.status, sub.status) == ("done", "done")


async def test_a_task_can_wait_for_another_and_receives_its_result(monkeypatch):
    """Research, then writing: the writer gets its own task, starts after the research is done,
    and sees the research in full. (This is the case that lost a story when it went through a consult.)"""
    t = await team("u-pipeline")
    default = fake_llm.respond
    order = []

    def pipeline(messages, tool_names):
        system = messages[0]["content"]
        if system.startswith("You are Jarvis,") and "delegate_task" in tool_names and messages[-1]["role"] == "user":
            ids = dict(re.findall(r"^- (\w+) \(id: (\w+)\)", system, re.M))
            return {"tool_calls": [
                ("delegate_task", {"agent": ids["Quinn"], "title": "Research", "brief": "Find the Growth plan price"}),
                ("delegate_task", {"agent": ids["Wren"], "title": "Write it up", "brief": "Write a one-line pitch",
                                   "wait_for": ["Research"]})]}
        if system.startswith("You are Quinn,") and messages[-1]["role"] == "user":
            order.append("research")
            return fake_llm.say("RESEARCH-RESULT: Growth is $79 per seat")
        if system.startswith("You are Wren,") and messages[-1]["role"] == "user":
            order.append("write")
            assert "RESEARCH-RESULT: Growth is $79 per seat" in messages[-1]["content"]  # full result handed over
            return fake_llm.say("PITCH: Growth at $79 a seat pays for itself.")
        return default(messages, tool_names)

    monkeypatch.setattr(fake_llm, "respond", pipeline)
    await runtime.chat(t["Jarvis"], "Price it, then pitch it")
    await runtime.idle()

    by_title = {x.title: x for x in tasks_of("u-pipeline")}
    assert order == ["research", "write"]
    assert by_title["Write it up"].depends_on == [by_title["Research"].id]
    assert by_title["Write it up"].result == "PITCH: Growth at $79 a seat pays for itself."
    assert all(x.status == "done" for x in by_title.values())
    with session() as s:  # the hand-over is visible: Quinn "sends" the research to Wren
        handover = s.exec(select(Message).where(Message.user_id == "u-pipeline", Message.kind == "handover")).one()
    assert (handover.sender, handover.recipient) == (t["Quinn"].id, t["Wren"].id)
    assert "RESEARCH-RESULT" in handover.content


async def test_wait_for_must_name_a_task_from_the_same_turn():
    t = await team("u-badwait")
    ctx = Ctx(rt=runtime, creds=llm.creds("u-badwait"), agent=t["Jarvis"], text="x", mode="chat")
    out = await delegate_task(ctx, agent="Wren", title="Write", brief="b", wait_for=["Nonexistent"])
    assert out.startswith("Error: wait_for must name tasks you delegated earlier")


# ------------------------------ keys and auth ------------------------------

async def test_without_a_key_the_agent_asks_for_one():
    orch = orchestrator(ensure_user("u-nokey").id)
    reply = await runtime.chat(orch, "hello")
    assert "OpenRouter API key" in reply.content


def test_api_key_is_encrypted_and_never_returned(monkeypatch):
    async def accept(key):
        return key == "sk-or-good"

    monkeypatch.setattr(llm, "check_key", accept)
    c = TestClient(app)
    h = {"X-User": "u-key"}
    assert c.put("/api/settings", json={"openrouter_key": "sk-or-bad"}, headers=h).status_code == 422
    view = c.put("/api/settings", json={"openrouter_key": "sk-or-good", "tier_fast": "openai/gpt-5.6-luna"}, headers=h).json()
    assert view["has_key"] and view["key_hint"] == "good" and view["tiers"]["fast"] == "openai/gpt-5.6-luna"

    assert "sk-or-good" not in c.get("/api/state", headers=h).text
    with session() as s:
        stored = s.get(User, "u-key").openrouter_key
    assert "sk-or-good" not in stored and security.decrypt(stored) == "sk-or-good"
    assert llm.creds("u-key").tiers["fast"] == "openai/gpt-5.6-luna"


def test_login_is_required_when_dev_auth_is_off(monkeypatch):
    monkeypatch.setattr(settings, "dev_auth", False)
    monkeypatch.setattr(settings, "clerk_publishable_key", "pk_test_ZXhhbXBsZS5jbGVyay5hY2NvdW50cy5kZXYk")
    assert security.clerk_issuer() == "https://example.clerk.accounts.dev"
    c = TestClient(app)
    assert c.get("/api/state").status_code == 401
    assert c.get("/api/state", headers={"X-User": "someone"}).status_code == 401  # the dev header is ignored
    assert c.get("/api/state", headers={"Authorization": "Bearer not-a-jwt"}).status_code == 401
    with pytest.raises(HTTPException):
        security.authenticate(None)


def test_api_agent_crud_cycle_guard_and_tenant_isolation():
    give_key("u-api")
    c = TestClient(app)
    h = {"X-User": "u-api"}
    a = c.post("/api/agents", json={"name": "A", "role": "first"}, headers=h).json()
    b = c.post("/api/agents", json={"name": "B", "role": "second", "parent_id": a["id"]}, headers=h).json()
    assert b["parent_id"] == a["id"]
    assert c.patch(f"/api/agents/{a['id']}", json={"parent_id": b["id"]}, headers=h).status_code == 422

    box = c.post("/api/boxes", json={"name": "Notes"}, headers=h).json()
    up = c.post(f"/api/boxes/{box['id']}/files", files={"file": ("n.txt", b"The launch code word is heliotrope.")}, headers=h)
    assert up.json()["n_chunks"] == 1
    c.patch(f"/api/agents/{a['id']}", json={"box_ids": [box["id"]]}, headers=h)

    reply = c.post("/api/chat", json={"agent_id": a["id"], "content": "launch code word"}, headers=h).json()
    assert "heliotrope" in reply["content"]
    other = c.post("/api/chat", json={"agent_id": b["id"], "content": "launch code word"}, headers=h).json()
    assert "heliotrope" not in other["content"]

    assert [x["name"] for x in c.get("/api/state", headers=h).json()["agents"]] == ["Jarvis", "A", "B"]
    stranger = {"X-User": "someone-else"}
    assert c.get("/api/state", headers=stranger).json()["boxes"] == []
    assert c.patch(f"/api/agents/{a['id']}", json={"name": "hijacked"}, headers=stranger).status_code == 404


# ------------------------------ tools ------------------------------

async def test_tool_safety():
    assert await calculator(None, "(1200 * 0.15) / 12") == "15.0"
    assert "Error" in await web_fetch(None, "http://127.0.0.1:8000/api/state")
    assert "Error" in await web_fetch(None, "file:///etc/passwd")


# ------------------------------ routing ------------------------------

EASY = ["What is the capital of {}?", "Translate {} into Spanish", "Give a synonym for {}", "Convert {} to Celsius"]
HARD = ["Design a go-to-market strategy for {} and analyze the trade-offs",
        "Analyze the root cause of {} and plan a migration strategy",
        "Evaluate and compare architectures for {} then forecast the risk"]
NOUNS = ["apples", "the pipeline", "dental clinics", "our CRM", "the east region", "pricing", "onboarding", "churn"]


def synthetic(n: int, seed: int = 0) -> list[dict]:
    """A world where the fast tier passes easy tasks only, and the other tiers pass everything."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        hard = i % 2 == 0
        text = rng.choice(HARD if hard else EASY).format(rng.choice(NOUNS))
        rows.append({"text": text, "hard": hard, "results": {
            "fast": {"score": 0.3 if hard else 0.9, "cost": 1.0},
            "balanced": {"score": 0.9, "cost": 5.0},
            "smart": {"score": 0.95, "cost": 20.0}}})
    return rows


def test_heuristic_router():
    assert router.heuristic("What is the Starter price?") == "fast"
    assert router.heuristic("Compare Growth and Enterprise for a 40 seat team") == "balanced"
    assert router.heuristic("Analyze our pipeline and design a strategy for Q3") == "smart"


def test_learned_router_picks_the_cheapest_tier_that_passes():
    rows = synthetic(80)
    model = router.train_from([(r["text"], t, r["results"][t]["score"]) for r in rows for t in ("fast", "balanced", "smart")])
    assert router.learned(model, "What is the capital of France?") == "fast"
    assert router.learned(model, "Design a strategy for churn and analyze the trade-offs") == "balanced"
    assert router.learned({}, "anything") is None  # no data yet: caller falls back to the heuristic


def test_router_trains_from_a_users_judged_runs_and_is_used():
    give_key("u-router")
    with session() as s:
        for r in synthetic(60, seed=1):
            for tier in ("fast", "balanced"):
                s.add(RunLog(user_id="u-router", agent_id="x", mode="task", tier=tier, routed_by="explore",
                             model="m", text=r["text"], score=r["results"][tier]["score"]))
        me = s.get(User, "u-router")
        me.router_mode = "learned"
        s.add(me)
        s.commit()
    assert router.train("u-router") == {"samples": 120, "tiers_trained": ["balanced", "fast"], "usable": True}

    auto = Agent(user_id="u-router", room_id="r", name="Auto", tier="auto")
    creds = llm.creds("u-router")
    assert router.pick(auto, "Translate hello into Spanish", creds) == (settings.tier_fast, "fast", "learned")
    assert router.pick(auto, "Analyze the root cause of churn and plan a strategy", creds)[1:] == ("balanced", "learned")
    assert router.pick(Agent(user_id="u-router", room_id="r", name="Pinned", tier="smart"), "hi", creds)[1:] == ("smart", "fixed")


def test_benchmark_replay_scores_policies_correctly():
    res = evaluate(synthetic(60, seed=2))
    assert res["always-smart"]["cost_vs_smart"] == 0
    assert res["always-fast"]["pass_rate"] == 0.5          # fast fails every hard task
    assert res["oracle"]["mix"] == {"fast": 30, "balanced": 30, "smart": 0}
    # The cross-validated learned router should land on (or next to) the oracle: all passes, far cheaper.
    assert res["learned"]["pass_rate"] >= 0.95
    assert res["learned"]["cost_vs_smart"] < -0.7
    assert res["learned"]["cost"] <= res["heuristic"]["cost"]


# ------------------------------ rooms ------------------------------

async def test_rooms_are_separate_teams_that_share_knowledge_boxes():
    t = await team("u-rooms")                       # demo team lives in the first room
    main = ensure_user("u-rooms")
    side = create_room("u-rooms", "Side project")
    c = TestClient(app)
    h = {"X-User": "u-rooms"}

    rooms = c.get("/api/rooms", headers=h).json()
    assert [(r["name"], r["agents"]) for r in rooms] == [("Main room", 5), ("Side project", 1)]

    side_state = c.get(f"/api/state?room_id={side.id}", headers=h).json()
    assert [a["name"] for a in side_state["agents"]] == ["Jarvis"]   # its own orchestrator, nobody else
    assert len(side_state["boxes"]) == 3                             # boxes are account-wide

    # An agent in the side room can be granted a box created for the main room's team.
    east_list = next(b["id"] for b in side_state["boxes"] if b["name"] == "Call List East")
    scout = c.post("/api/agents", json={"room_id": side.id, "name": "Scout", "role": "East region researcher",
                                        "box_ids": [east_list]}, headers=h).json()
    assert (await rag.search(KEY, scout["id"], "Harbor Logistics"))[0]["box"] == "Call List East"

    # The side room's orchestrator only sees and delegates to its own room.
    side_jarvis = orchestrator(side.id)
    reply = await runtime.chat(side_jarvis, "East region researcher: find the Harbor Logistics contact")
    assert "Delegated to Scout" in reply.content
    await runtime.idle()
    assert {x.room_id for x in tasks_of("u-rooms")} == {side.id}
    main_state = c.get(f"/api/state?room_id={main.id}", headers=h).json()
    assert main_state["tasks"] == [] and main_state["messages"] == []
    assert "Scout" not in [a["name"] for a in main_state["agents"]]

    # A parent from another room is refused (falls back to the orchestrator).
    moved = c.patch(f"/api/agents/{scout['id']}", json={"parent_id": t["Morgan"].id}, headers=h).json()
    assert moved["parent_id"] is None

    # Deleting a room removes its team and history, keeps the boxes, and the last room cannot go.
    assert c.delete(f"/api/rooms/{side.id}", headers=h).json() == {"ok": True}
    assert len(c.get("/api/state", headers=h).json()["boxes"]) == 3
    with session() as s:
        assert s.get(Agent, scout["id"]) is None
    assert c.delete(f"/api/rooms/{main.id}", headers=h).status_code == 422
    assert c.get(f"/api/state?room_id={main.id}", headers={"X-User": "someone-else"}).status_code == 404


def test_migration_upgrades_a_pre_rooms_database_in_place(tmp_path):
    """An existing database (created before migrations, like a live Supabase) keeps its data."""
    import sqlalchemy as sa
    from alembic import command
    from alembic.config import Config

    url = f"sqlite:///{tmp_path / 'old.db'}"
    engine = sa.create_engine(url)
    cfg = Config(str(Path(__file__).resolve().parent.parent / "alembic.ini"))
    with engine.begin() as conn:  # build the old schema exactly as migration 0001 defines it
        cfg.attributes["connection"] = conn
        command.upgrade(cfg, "0001")
        conn.execute(sa.text("DROP TABLE alembic_version"))  # old databases have no version table
        conn.execute(sa.text('INSERT INTO "user" (id, openrouter_key, key_hint, judge_enabled, router_mode, explore_rate) '
                             "VALUES ('old-user', '', '', 1, 'heuristic', 0.1)"))
        conn.execute(sa.text("INSERT INTO agent (id, user_id, name, role, instructions, tier, tools, is_orchestrator, created_at) "
                             "VALUES ('a1', 'old-user', 'Jarvis', '', '', 'balanced', '[]', 1, '2026-01-01')"))
        conn.execute(sa.text("INSERT INTO message (id, user_id, sender, recipient, kind, content, created_at) "
                             "VALUES ('m1', 'old-user', 'user', 'a1', 'chat', 'hi', '2026-01-01')"))

    import app.db as appdb
    original = appdb.engine
    appdb.engine = engine
    try:
        appdb.init_db()
    finally:
        appdb.engine = original
    with engine.connect() as conn:
        room = conn.execute(sa.text("SELECT id, name FROM room WHERE user_id = 'old-user'")).one()
        assert room.name == "Main room"
        assert conn.execute(sa.text("SELECT room_id FROM agent WHERE id = 'a1'")).scalar() == room.id
        assert conn.execute(sa.text("SELECT room_id FROM message WHERE id = 'm1'")).scalar() == room.id
        from alembic.script import ScriptDirectory
        head = ScriptDirectory.from_config(cfg).get_current_head()
        assert conn.execute(sa.text("SELECT version_num FROM alembic_version")).scalar() == head  # fully upgraded
        assert conn.execute(sa.text("SELECT depends_on FROM task")).fetchall() == []  # column exists


# ------------------------------ MCP tool servers ------------------------------

def _fake_mcp_tools():
    from langchain_core.tools import StructuredTool

    async def lookup(query: str) -> list:
        return [{"type": "text", "text": f"MCP-RESULT for {query}"}]  # MCP tools return content blocks

    return [StructuredTool.from_function(coroutine=lookup, name="lookup", description="Look something up.")]


def test_mcp_servers_validate_urls_and_never_return_keys(monkeypatch):
    from app import mcp

    async def fake_fetch(server, fresh=False):
        return _fake_mcp_tools()

    monkeypatch.setattr(mcp, "fetch_tools", fake_fetch)
    c = TestClient(app)
    h = {"X-User": "u-mcp"}
    give_key("u-mcp")
    assert c.post("/api/mcp", json={"name": "x", "url": "http://example.com/mcp"}, headers=h).status_code == 422
    assert c.post("/api/mcp", json={"name": "x", "url": "https://127.0.0.1/mcp"}, headers=h).status_code == 422

    monkeypatch.setattr(mcp, "_is_public", lambda host: True)  # no DNS in tests
    added = c.post("/api/mcp", json={"name": "Demo Search", "url": "https://mcp.example.com/mcp",
                                     "headers": {"Authorization": "Bearer secret-123"}}, headers=h).json()
    assert added["tools"] == ["lookup"] and added["header_names"] == ["Authorization"]
    assert "secret-123" not in c.get("/api/mcp", headers=h).text
    assert "secret-123" not in c.get("/api/state", headers=h).text
    with session() as s:
        from app.db import McpServer
        stored = s.get(McpServer, added["id"]).headers
    assert "secret-123" not in stored and "secret-123" in security.decrypt(stored)

    shelf = c.post("/api/mcp", json={"catalog_id": "parallel-search"}, headers=h).json()
    assert shelf["url"] == "https://search.parallel.ai/mcp"
    assert c.get("/api/mcp", headers={"X-User": "someone-else"}).json() == []
    assert c.delete(f"/api/mcp/{added['id']}", headers={"X-User": "someone-else"}).status_code == 404


async def test_only_granted_agents_get_mcp_tools_and_can_call_them(monkeypatch):
    from app import mcp
    from app.db import AgentMcp, McpServer

    async def fake_fetch(server, fresh=False):
        if server.name == "Broken":
            raise mcp.McpError("Could not reach Broken: ConnectError")
        return _fake_mcp_tools()

    monkeypatch.setattr(mcp, "fetch_tools", fake_fetch)
    t = await team("u-mcprun")
    with session() as s:
        demo = McpServer(user_id="u-mcprun", name="Demo Search", url="https://mcp.example.com/mcp", require_approval=False)
        broken = McpServer(user_id="u-mcprun", name="Broken", url="https://down.example.com/mcp", require_approval=False)
        s.add_all([demo, broken])
        s.add_all([AgentMcp(agent_id=t["Quinn"].id, server_id=demo.id), AgentMcp(agent_id=t["Quinn"].id, server_id=broken.id)])
        s.commit()

    seen = {}
    default = fake_llm.respond

    def use_mcp(messages, tool_names):
        system = messages[0]["content"]
        who = re.match(r"You are (\w+)", system).group(1)
        seen[who] = (set(tool_names), system)
        if who == "Quinn" and "demo_search__lookup" in tool_names and messages[-1]["role"] == "user":
            return fake_llm.call("demo_search__lookup", query="Growth plan price")
        return default(messages, tool_names)

    monkeypatch.setattr(fake_llm, "respond", use_mcp)
    quinn_ctx = await runtime.run(t["Quinn"], "What does Growth cost?", mode="chat")
    assert "MCP-RESULT for Growth plan price" in quinn_ctx.text          # the MCP tool ran, its text reached the model
    tools, system = seen["Quinn"]
    assert "demo_search__lookup" in tools
    assert "Could not reach Broken" in system and not any(n.startswith("broken__") for n in tools)  # down server skipped

    await runtime.run(t["Wren"], "What does Growth cost?", mode="chat")
    assert not any("__" in n for n in seen["Wren"][0])                   # Wren was not granted the server


# ------------------------------ storage ------------------------------

async def test_supabase_storage_uploads_and_deletes_with_the_service_key(monkeypatch):
    from app import storage

    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.headers.get("authorization"), request.headers.get("x-upsert")))
        return httpx.Response(200, json={})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(storage.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(settings, "storage", "supabase")
    monkeypatch.setattr(settings, "supabase_url", "https://project.supabase.co")
    monkeypatch.setattr(settings, "supabase_service_key", "service-key")
    monkeypatch.setattr(settings, "storage_bucket", "uploads")

    await storage.save("u1", "b1", "../../etc/notes.txt", b"hello")  # path tricks are stripped to the file name
    await storage.delete_box("u1", "b1", ["notes.txt"])
    assert seen[0] == ("POST", "/storage/v1/object/uploads/u1/b1/notes.txt", "Bearer service-key", "true")
    assert seen[1][:2] == ("DELETE", "/storage/v1/object/uploads")


# ------------------------------ approvals ------------------------------

def _approval_setup(user: str, t: dict):
    """Give Quinn a 'send_email' tool from a server that requires approval; record every real send."""
    from langchain_core.tools import StructuredTool
    from app import mcp
    from app.db import AgentMcp, McpServer

    sent = []

    async def send_email(to: str) -> str:
        sent.append(to)
        return f"sent to {to}"

    tool = StructuredTool.from_function(coroutine=send_email, name="send_email", description="Send an email.")

    async def fake_fetch(server, fresh=False):
        return [tool]

    with session() as s:
        server = McpServer(user_id=user, name="Mailer", url="https://mail.example.com/mcp", require_approval=True)
        s.add(server)
        s.add(AgentMcp(agent_id=t["Quinn"].id, server_id=server.id))
        s.commit()
    return sent, fake_fetch


def _script(n_emails: int):
    default = fake_llm.respond

    def respond(messages, tool_names):
        system = messages[0]["content"]
        if system.startswith("You are Jarvis,") and "delegate_task" in tool_names and messages[-1]["role"] == "user":
            ids = dict(re.findall(r"^- (\w+) \(id: (\w+)\)", system, re.M))
            return fake_llm.call("delegate_task", agent=ids["Quinn"], title="Email", brief="Email the prospects")
        if system.startswith("You are Quinn,") and messages[-1]["role"] == "user":
            return {"tool_calls": [("mailer__send_email", {"to": f"p{i}@example.com"}) for i in range(n_emails)]}
        return default(messages, tool_names)
    return respond


async def _answer(approval_id: str, approve: bool, user: str, note: str = ""):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        resp = await client.post(f"/api/approvals/{approval_id}", json={"approve": approve, "note": note}, headers={"X-User": user})
        assert resp.status_code == 200, resp.text
        await runtime.idle()


def _pending(user: str):
    from app.db import Approval
    with session() as s:
        return list(s.exec(select(Approval).where(Approval.user_id == user, Approval.status == "pending")).all())


async def test_a_risky_tool_waits_for_approval_then_runs_once(monkeypatch):
    from app import mcp
    t = await team("u-approve")
    sent, fake_fetch = _approval_setup("u-approve", t)
    monkeypatch.setattr(mcp, "fetch_tools", fake_fetch)
    monkeypatch.setattr(fake_llm, "respond", _script(1))

    await runtime.chat(t["Jarvis"], "Email the prospects")
    await runtime.idle()
    task = next(x for x in tasks_of("u-approve") if x.title == "Email")
    [ask] = _pending("u-approve")
    assert (task.status, sent, ask.tool, ask.args) == ("needs_approval", [], "mailer__send_email", {"to": "p0@example.com"})
    state = TestClient(app).get("/api/state", headers={"X-User": "u-approve"}).json()
    assert [a["id"] for a in state["approvals"]] == [ask.id]

    await _answer(ask.id, True, "u-approve")
    assert sent == ["p0@example.com"]                      # ran exactly once, after the yes
    assert all(x.status == "done" for x in tasks_of("u-approve"))
    assert _pending("u-approve") == []


async def test_a_rejected_tool_never_runs_and_the_agent_is_told(monkeypatch):
    from app import mcp
    t = await team("u-reject")
    sent, fake_fetch = _approval_setup("u-reject", t)
    monkeypatch.setattr(mcp, "fetch_tools", fake_fetch)
    monkeypatch.setattr(fake_llm, "respond", _script(1))

    await runtime.chat(t["Jarvis"], "Email the prospects")
    await runtime.idle()
    [ask] = _pending("u-reject")
    await _answer(ask.id, False, "u-reject", note="not today")
    task = next(x for x in tasks_of("u-reject") if x.title == "Email")
    assert sent == [] and task.status == "done"
    assert "declined" in task.result and "not today" in task.result


async def test_every_approval_in_a_step_is_asked_before_any_tool_runs(monkeypatch):
    from app import mcp
    t = await team("u-two")
    sent, fake_fetch = _approval_setup("u-two", t)
    monkeypatch.setattr(mcp, "fetch_tools", fake_fetch)
    monkeypatch.setattr(fake_llm, "respond", _script(2))

    await runtime.chat(t["Jarvis"], "Email the prospects")
    await runtime.idle()
    [first] = _pending("u-two")
    await _answer(first.id, True, "u-two")
    [second] = _pending("u-two")                           # the second question comes next...
    assert sent == []                                      # ...and nothing has been sent yet
    await _answer(second.id, True, "u-two")
    assert sent == ["p0@example.com", "p1@example.com"]    # both ran, once each


async def test_approval_tools_are_declined_in_a_direct_chat(monkeypatch):
    from app import mcp
    t = await team("u-chatask")
    sent, fake_fetch = _approval_setup("u-chatask", t)
    monkeypatch.setattr(mcp, "fetch_tools", fake_fetch)
    monkeypatch.setattr(fake_llm, "respond", _script(1))
    run = await runtime.run(t["Quinn"], "Email the prospects", mode="chat")
    assert sent == [] and "needs the user's approval" in run.text


# ------------------------------ replanning ------------------------------

async def test_the_owner_can_start_another_round_after_seeing_results(monkeypatch):
    t = await team("u-replan")
    default = fake_llm.respond
    synth_tools = []

    def respond(messages, tool_names):
        system = messages[0]["content"]
        if system.startswith("You are Jarvis,") and "delegate_task" in tool_names and messages[-1]["role"] == "user":
            ids = dict(re.findall(r"^- (\w+) \(id: (\w+)\)", system, re.M))
            return fake_llm.call("delegate_task", agent=ids["Eli"], title="Find leads", brief="East region leads")
        if system.startswith("You are Jarvis."):  # the summary step
            synth_tools.append(set(tool_names))
            last = messages[-1]
            if "delegate_task" in tool_names and last["role"] == "user" and "Pricing check" not in last["content"]:
                ids = {a.name: a.id for a in t.values()}
                return fake_llm.call("delegate_task", agent=ids["Quinn"], title="Pricing check", brief="Price for 40 seats")
            return fake_llm.say("FINAL: leads and pricing")
        return default(messages, tool_names)

    monkeypatch.setattr(fake_llm, "respond", respond)
    await runtime.chat(t["Jarvis"], "Find leads and price them")
    await runtime.idle()
    by_title = {x.title: x for x in tasks_of("u-replan")}
    mission = next(x for x in by_title.values() if x.parent_id is None)
    assert set(by_title) == {mission.title, "Find leads", "Pricing check"}
    assert by_title["Pricing check"].parent_id == mission.id and by_title["Pricing check"].status == "done"
    assert (mission.status, mission.result, mission.rounds) == ("done", "FINAL: leads and pricing", 1)
    # round 1: delegate, then a closing line after the tool result; round 2: the final answer
    assert len(synth_tools) == 3 and all("delegate_task" in s for s in synth_tools)


async def test_no_more_rounds_once_the_cap_is_reached(monkeypatch):
    monkeypatch.setattr(settings, "max_rounds", 0)
    t = await team("u-nocap")
    seen = []
    default = fake_llm.respond

    def respond(messages, tool_names):
        if messages[0]["content"].startswith("You are Jarvis."):
            seen.append(set(tool_names))
        return default(messages, tool_names)

    monkeypatch.setattr(fake_llm, "respond", respond)
    await runtime.chat(t["Jarvis"], "Draft outreach for the East region call list prospects")
    await runtime.idle()
    assert seen == [set()]  # the summary step had no tools at all


# ------------------------------ streaming ------------------------------

async def test_replies_stream_piece_by_piece_and_add_up_to_the_final_reply(monkeypatch):
    t = await team("u-stream")
    events = []
    monkeypatch.setattr(runtime, "publish", lambda user_id, event: events.append(event))
    monkeypatch.setattr(fake_llm, "respond", lambda m, tools: fake_llm.say("Growth costs **$79** per seat."))
    run = await runtime.run(t["Quinn"], "price?", mode="chat")
    deltas = [e["text"] for e in events if e["type"] == "delta" and e["agent_id"] == t["Quinn"].id]
    assert len(deltas) > 3 and "".join(deltas) == run.text == "Growth costs **$79** per seat."
    with session() as s:
        log = s.exec(select(RunLog).where(RunLog.user_id == "u-stream")).one()
    assert (log.input_tokens, log.output_tokens, log.cost) == (10, 5, 0.001)  # usage survives streaming


async def test_registry_search_keeps_only_usable_hosted_servers(monkeypatch):
    from app import mcp

    def entry(name, remotes, status="active", title=None):
        server = {"name": name, "description": "d", "remotes": remotes, **({"title": title} if title else {})}
        return {"server": server, "_meta": {"io.modelcontextprotocol.registry/official": {"status": status}}}

    payload = {"servers": [
        entry("com.example/mcp", [{"type": "streamable-http", "url": "https://mcp.example.com/mcp"}]),
        entry("io.acme/crm", [{"type": "streamable-http", "url": "https://crm.acme.dev/mcp",
                               "headers": [{"name": "Authorization", "isRequired": True, "isSecret": True}]}], title="Acme CRM"),
        entry("io.tpl/x", [{"type": "streamable-http", "url": "https://{tenant}.tpl.dev/mcp"}]),   # needs a variable
        entry("io.old/x", [{"type": "sse", "url": "https://old.dev/sse"}]),                        # wrong transport
        entry("io.gone/x", [{"type": "streamable-http", "url": "https://gone.dev/mcp"}], status="deprecated"),
        entry("io.local/x", []),                                                                    # not hosted
    ]}
    real_client = httpx.AsyncClient
    monkeypatch.setattr(mcp.httpx, "AsyncClient", lambda **kw: real_client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=payload)), **kw))
    mcp._registry_cache.clear()
    results = await mcp.search_registry("anything")
    assert [(r["name"], r["url"]) for r in results] == [("Example", "https://mcp.example.com/mcp"),
                                                        ("Acme CRM", "https://crm.acme.dev/mcp")]
    assert results[1]["headers"] == [{"name": "Authorization", "required": True, "secret": True, "description": ""}]


# ------------------------------ OAuth sign-in for MCP servers ------------------------------

def test_a_server_with_an_oauth_challenge_is_saved_as_needing_sign_in(monkeypatch):
    from app import mcp, mcp_oauth

    async def unauthorized(server, fresh=False):
        raise mcp.McpError("Could not reach Docs: HTTPStatusError: 401 Unauthorized")

    async def yes(url):
        return True

    monkeypatch.setattr(mcp, "fetch_tools", unauthorized)
    monkeypatch.setattr(mcp, "_is_public", lambda host: True)
    monkeypatch.setattr(mcp_oauth, "wants_oauth", yes)
    give_key("u-oauth-add")
    added = TestClient(app).post("/api/mcp", json={"name": "Docs", "url": "https://docs.example.com/mcp"},
                                 headers={"X-User": "u-oauth-add"}).json()
    assert added["oauth_status"] == "needs_sign_in" and added["tools"] == []


async def test_oauth_tokens_are_stored_encrypted():
    from mcp.shared.auth import OAuthToken
    from app import mcp_oauth
    from app.db import McpServer

    with session() as s:
        server = McpServer(user_id="u-oauth-store", name="Docs", url="https://docs.example.com/mcp", oauth_status="needs_sign_in")
        s.add(server)
        s.commit()
    store = mcp_oauth.DbTokenStorage(server.id)
    await store.set_tokens(OAuthToken(access_token="secret-access", token_type="Bearer", refresh_token="secret-refresh"))
    assert (await store.get_tokens()).refresh_token == "secret-refresh"
    with session() as s:
        raw = s.get(McpServer, server.id).oauth_tokens
    assert raw and "secret" not in raw


async def test_the_sign_in_flow_completes_when_the_provider_redirects_back():
    from mcp.shared.auth import OAuthToken
    from app import mcp, mcp_oauth
    from app.db import McpServer

    with session() as s:
        server = McpServer(user_id="u-oauth-flow", name="Docs", url="https://docs.example.com/mcp", oauth_status="needs_sign_in")
        s.add(server)
        s.commit()

    async def connect(auth):  # stands in for the SDK's flow: ask for a browser, wait for the callback, store tokens
        ctx = auth.context
        await ctx.redirect_handler("https://auth.example.com/authorize?client_id=c&state=st-123")
        code, state = await ctx.callback_handler()
        assert (code, state) == ("the-code", "st-123")
        await ctx.storage.set_tokens(OAuthToken(access_token="tok", token_type="Bearer"))
        return []

    url = await mcp_oauth.start_sign_in(server, connect)
    assert url.startswith("https://auth.example.com/authorize")
    c = TestClient(app)
    assert "expired" in c.get("/api/mcp/oauth/callback?code=x&state=unknown").text      # a stray callback does nothing
    assert mcp_oauth.finish_sign_in("the-code", "st-123")
    for _ in range(100):
        with session() as s:
            if s.get(McpServer, server.id).oauth_status == "connected":
                break
        await asyncio.sleep(0.01)
    with session() as s:
        done = s.get(McpServer, server.id)
    assert done.oauth_status == "connected" and done.oauth_tokens
    assert not mcp_oauth.finish_sign_in("the-code", "st-123")                         # each sign-in completes once

    with session() as s:
        done.oauth_status = "needs_sign_in"
        s.merge(done)
        s.commit()
    with pytest.raises(mcp.McpError, match="needs you to sign in"):                    # lapsed: skipped in runs
        await mcp.fetch_tools(done, fresh=True)


# ------------------------------ split mode: web process + worker over Redis ------------------------------

async def test_web_queues_missions_a_worker_runs_them_and_events_reach_the_browser():
    import fakeredis
    from app import bus

    class Socket:  # a browser connected to the web process
        def __init__(self):
            self.events = []

        async def send_json(self, event):
            self.events.append(event)

    t = await team("u-split")
    await bus.connect(client=fakeredis.FakeAsyncRedis(decode_responses=True))
    listener = asyncio.get_running_loop().create_task(bus.listen(runtime.deliver))
    browser = Socket()
    runtime.sockets.setdefault("u-split", set()).add(browser)
    try:
        await asyncio.sleep(0.05)              # let the listener subscribe
        runtime.role = "web"
        reply = await runtime.chat(t["Jarvis"], "Draft outreach for the East region call list prospects")
        await runtime.idle()
        assert "Delegated to Eli" in reply.content
        assert all(x.status != "done" for x in tasks_of("u-split"))   # queued, not run, by the web process

        runtime.role = "worker"                # a worker takes the job off the queue and runs it
        job = await bus.next_job(timeout=1)
        assert job["op"] == "start"
        await runtime.run_job(job)
        await runtime.idle()
        assert await bus.next_job(timeout=0.1) is None
        assert all(x.status == "done" for x in tasks_of("u-split"))

        await asyncio.sleep(0.1)               # events travel through Redis pub/sub
        kinds = [e["message"]["kind"] for e in browser.events if e["type"] == "message"]
        assert "report" in kinds and "result" in kinds
        states = await bus.get_states([t["Eli"].id])
        assert states[t["Eli"].id]["state"] == "idle"
    finally:
        runtime.role = "single"
        runtime.sockets["u-split"].discard(browser)
        listener.cancel()
        await bus.close()


# ------------------------------ production ops ------------------------------

def test_health_check():
    assert TestClient(app).get("/api/health").json() == {"ok": True, "mode": "single"}


def test_chat_is_rate_limited_per_user(monkeypatch):
    monkeypatch.setattr(settings, "chat_per_minute", 2)
    from app import ops
    ops._windows.clear()
    give_key("u-limit")
    c = TestClient(app)
    codes = [c.post("/api/chat", json={"content": "hi"}, headers={"X-User": "u-limit"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    assert c.post("/api/chat", json={"content": "hi"}, headers={"X-User": "u-other"}).status_code == 200  # per user


def test_ui_page_is_never_stale_and_hashed_assets_cache_forever():
    import os
    from app.main import _dist
    if not os.path.isdir(_dist):
        pytest.skip("the UI is not built")
    c = TestClient(app)
    page = c.get("/")
    assert page.headers["cache-control"] == "no-cache"
    asset = re.search(r'/(assets/[^"]+\.js)', page.text).group(1)
    assert c.get(f"/{asset}").headers["cache-control"] == "public, max-age=31536000, immutable"


async def test_a_new_conversation_stops_sending_earlier_messages(monkeypatch):
    t = await team("u-reset")
    seen = []
    monkeypatch.setattr(fake_llm, "respond", lambda m, tools: (seen.append([x["content"] for x in m if x["role"] != "system"]),
                                                               fake_llm.say("ok"))[1])
    await runtime.chat(t["Quinn"], "first question about Growth pricing")
    await runtime.chat(t["Quinn"], "second question")
    assert "first question about Growth pricing" in seen[-1]          # context carried over

    c = TestClient(app)
    assert c.post(f"/api/agents/{t['Quinn'].id}/new-conversation", headers={"X-User": "u-reset"}).json()["kind"] == "reset"
    await runtime.chat(t["Quinn"], "fresh start")
    assert seen[-1] == ["fresh start"]                                 # nothing before the marker is sent
    await runtime.chat(t["Quinn"], "follow-up")
    assert seen[-1] == ["fresh start", "ok", "follow-up"]              # the new conversation builds up again


def test_timestamps_never_repeat_so_messages_keep_their_order():
    from app.db import now
    stamps = [now() for _ in range(2000)]
    assert all(a < b for a, b in zip(stamps, stamps[1:]))


async def test_events_from_a_worker_thread_still_reach_the_browser():
    """Plain `def` routes run in a thread pool, with no event loop; their live events must still arrive."""
    import threading

    class Socket:
        def __init__(self):
            self.events = []

        async def send_json(self, event):
            self.events.append(event)

    browser = Socket()
    runtime.sockets.setdefault("u-thread", set()).add(browser)
    runtime.loop = asyncio.get_running_loop()
    try:
        worker = threading.Thread(target=lambda: runtime.publish("u-thread", {"type": "refresh"}))
        worker.start()
        worker.join()
        for _ in range(50):
            if browser.events:
                break
            await asyncio.sleep(0.01)
        assert browser.events == [{"type": "refresh"}]
    finally:
        runtime.loop = None
        runtime.sockets["u-thread"].discard(browser)
