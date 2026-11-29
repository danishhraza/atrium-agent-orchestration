"""The agent runtime: live events, database writes, and the entry points into the LangGraph engine.

Lifecycle of a mission (the graphs themselves are in engine.py):
  user -> chat()             the orchestrator answers directly, or calls delegate_task
       -> drive(mission)     a mission graph runs on thread_id = mission id:
                               run_task    each assignee works its task through the agent graph; it may
                                           consult a teammate, hand the task off, or delegate further
                               synthesize  when a task's subtasks are finished, its owner writes the answer
       -> report to the user
  Every step is checkpointed. If something fails the mission pauses; retry() continues it from the
  last checkpoint. Every run is logged with its cost (RunLog), finished tasks are scored by an LLM
  judge, and those scores are what the learned router trains on.
"""
import asyncio
import contextvars
import time
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage, convert_to_messages
from langgraph.config import get_config
from langgraph.errors import GraphBubbleUp
from langgraph.types import Command
from sqlmodel import or_, select

from . import bus, engine, llm, mcp, rag, router, telemetry
from .config import settings
from .db import Agent, Approval, Message, RunLog, Task, new_id, now, quick, session
from .judge import judge
from .tools import Ctx, tools_for

ORCHESTRATOR_GUIDE = """How to work:
- You are the user's single point of contact for their agent team.
- Answer directly when the request is a simple question you can answer yourself.
- Otherwise call delegate_task for each piece of work, choosing the agent whose role fits best. Split
  work across several agents when it has independent parts. Each brief must be self-contained.
- When one piece needs another's output (research, then writing), delegate both now and set wait_for on
  the later one; it starts with the earlier results in hand. Never ask an agent to pass work on to a
  teammate: give each agent its own task instead.
- After delegating, tell the user in one or two sentences who is doing what. Do not invent results;
  you will be called again with the real results when the work is finished.
- For questions about progress, pending work or what agents said to each other, use team_status and read_comms.
- If the user asks to retry, try again or continue after something failed, call retry_failed. It continues
  the paused work from where it stopped; do not delegate the work again from scratch.
- Replies are shown as Markdown; keep links and tables from your team's results intact."""

AGENT_GUIDE = """How to work:
- Do the work yourself with your tools. Search your knowledge boxes before answering from memory.
- message_agent: ask a teammate when they hold knowledge or a skill you lack.
- handoff_task: only when the task clearly belongs to a teammate's role rather than yours.
- Finish with the result itself, written for the person who asked. Say plainly what you could not do.
- If a teammate wrote part of your deliverable (a draft, a story, a table), include their text in full,
  not a description of it.
- Replies are shown as Markdown. Use short headings and lists; a table to compare options; and for products
  or sources give the name as a link to its real page (and an image only if you have its real URL). Never invent links."""

REPLAN_GUIDE = """If the results show that the request needs more work before it can be answered well (a finding
that needs another agent's skill, a gap, a draft that needs another pass), you may call delegate_task now
(wait_for works as usual); you will be called again with all results. You can do this {rounds} more
time(s). Only do it when it clearly improves the answer; otherwise write the final answer now."""

SYNTH_GUIDE = """Your team has finished the work you delegated. Using only the results below, write the final
answer to the original request. Be direct, attribute work to the agent who did it where useful, and flag
anything that failed or is missing. Deliverables the user asked for (a story, a draft, a table, a list of
products) go into your answer in full, exactly as written; never replace them with a description."""


@dataclass
class Run:
    text: str
    trace_id: str | None
    ctx: Ctx
    log_id: str | None = None  # RunLog row, for attaching the judge score later


class Runtime:
    def __init__(self):
        self.states: dict[str, dict] = {}            # agent_id -> {state, detail, peer}
        self.active: dict[str, int] = {}             # agent_id -> runs in flight
        self.locks: dict[str, asyncio.Lock] = {}     # one task at a time per agent
        self.mission_locks: dict[str, asyncio.Lock] = {}  # one graph run at a time per mission thread
        self.loop: asyncio.AbstractEventLoop | None = None  # the server's event loop, set at startup
        self.role = "single"  # single: API and missions here | web: queue missions for workers | worker
        self.sockets: dict[str, set] = {}            # user_id -> websockets
        self.bg: set[asyncio.Task] = set()

    # ------------------------------ events ------------------------------

    def publish(self, user_id: str, event: dict) -> None:
        """Send a live event to the user's browsers: directly, or through Redis when processes are split."""
        if bus.enabled():
            self._bg(bus.publish(user_id, event))
        else:
            self.deliver(user_id, event)

    def deliver(self, user_id: str, event: dict) -> None:
        """Hand an event to the WebSockets connected to this process."""
        for ws in list(self.sockets.get(user_id, ())):
            self._bg(self._send(user_id, ws, event))

    # ------------------------------ mission jobs ------------------------------

    def submit(self, job: dict) -> None:
        """Start mission work. In one process it runs here; with Redis the web process queues it for a
        worker. Jobs: {"op": "start", "mission_id", "state"}, {"op": "resume", "mission_id"},
        {"op": "answer", "mission_id", "resume": {interrupt_id: answer}}."""
        if self.role == "web":
            self._bg(bus.enqueue(job))
        else:
            self.run_job(job)

    def run_job(self, job: dict) -> asyncio.Task:
        mid = job["mission_id"]
        if job["op"] == "start":
            coro = self.drive(mid, job["state"])
        elif job["op"] == "resume":
            coro = self._resume(mid)
        else:
            coro = self.drive(mid, Command(resume=job["resume"]))
        return self._bg(coro, fresh_context=True)

    async def _send(self, user_id, ws, event):
        try:
            await ws.send_json(event)
        except Exception:
            self.sockets.get(user_id, set()).discard(ws)

    def _bg(self, coro, fresh_context: bool = False) -> asyncio.Task | None:
        # fresh_context: background work must start its own Langfuse trace instead of
        # nesting under whichever trace happened to schedule it.
        ctx = contextvars.Context() if fresh_context else None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Called from a worker thread (FastAPI runs plain `def` routes in a thread pool): hand the
            # work to the server's event loop instead of failing.
            if self.loop is None or self.loop.is_closed():
                coro.close()
                return None
            self.loop.call_soon_threadsafe(lambda: self._bg(coro, fresh_context))
            return None
        t = loop.create_task(coro, context=ctx)
        self.bg.add(t)
        t.add_done_callback(self.bg.discard)
        return t

    async def idle_or_cancel(self, timeout: float = 5) -> None:
        """On shutdown: give background work a moment, then cancel it. Cancelled missions are not lost:
        they are resumed from their last checkpoint on the next start."""
        if self.bg:
            _, pending = await asyncio.wait(list(self.bg), timeout=timeout)
            for t in pending:
                t.cancel()

    async def idle(self) -> None:
        """Wait until all background work has finished (used by tests and evals)."""
        while self.bg:
            # The sleep(0) is required: waiting on already-finished tasks returns without yielding,
            # so their done-callbacks (which remove them from self.bg) would never get to run.
            await asyncio.sleep(0)
            pending = [t for t in self.bg if not t.done()]
            if pending:
                await asyncio.wait(pending)

    def set_state(self, agent: Agent, state: str, detail: str = "", peer: str | None = None) -> None:
        self.states[agent.id] = {"state": state, "detail": detail, "peer": peer}
        if bus.enabled():
            self._bg(bus.set_state(agent.id, self.states[agent.id]))
        self.publish(agent.user_id, {"type": "state", "agent_id": agent.id, **self.states[agent.id]})

    def stream(self, agent: Agent, text: str) -> None:
        """A piece of a reply the agent is writing right now (token streaming). Not stored: the finished
        reply arrives as a normal message."""
        self.publish(agent.user_id, {"type": "delta", "agent_id": agent.id, "text": text})

    def say(self, room: Agent | Task, sender, recipient, kind, content, task_id=None, trace_id=None) -> Message:
        """Log a message. `room` is any agent or task in the room it belongs to."""
        user_id = room.user_id
        msg = Message(user_id=user_id, room_id=room.room_id, sender=sender, recipient=recipient, kind=kind, content=content,
                      task_id=task_id, trace_id=trace_id)
        with quick() as s:  # one INSERT: no transaction round trips
            s.add(msg)
            s.commit()
        self.publish(user_id, {"type": "message", "message": msg.model_dump(mode="json")})
        return msg

    def save_task(self, task: Task) -> None:
        task.updated_at = now()
        with quick() as s:
            s.merge(task)
            s.commit()
        self.publish(task.user_id, {"type": "task", "task": task.model_dump(mode="json")})

    # ------------------------------ the run loop ------------------------------

    def _system_prompt(self, agent: Agent, mode: str, team: list[Agent], boxes: list, task_rounds_left: int = 0) -> str:
        if mode == "synthesize":
            prompt = f"You are {agent.name}. {telemetry.prompt('atrium-synthesize', SYNTH_GUIDE)}"
            if task_rounds_left:
                prompt += "\n\n" + REPLAN_GUIDE.format(rounds=task_rounds_left)
            return prompt
        parts = [f"You are {agent.name}, an AI agent on the user's team.", f"Role: {agent.role}"]
        if agent.instructions:
            parts.append(agent.instructions)
        others = [a for a in team if a.id != agent.id and not a.is_orchestrator]
        delegable = others if agent.is_orchestrator else [a for a in others if a.parent_id == agent.id]
        names = {a.id: a.name for a in team}
        if delegable:
            parts.append("Agents you can delegate to:\n" + "\n".join(
                f"- {a.name} (id: {a.id}) — {a.role}"
                + (f" [reports to {names[a.parent_id]}]" if agent.is_orchestrator and a.parent_id in names else "")
                for a in delegable))
        peers = [a for a in others if a not in delegable]
        if peers:
            parts.append("Other teammates:\n" + "\n".join(f"* {a.name}: {a.role}" for a in peers))
        if boxes:
            parts.append("Your knowledge boxes: " + ", ".join(f"{b.name} ({b.description})" if b.description else b.name for b in boxes))
        if agent.is_orchestrator or delegable:
            parts.append(telemetry.prompt("atrium-orchestrator", ORCHESTRATOR_GUIDE))
        if not agent.is_orchestrator:
            parts.append(telemetry.prompt("atrium-agent", AGENT_GUIDE))
        return "\n\n".join(parts)

    async def run(self, agent: Agent, text: str, *, mode: str, task: Task | None = None, history: list[dict] = (),
                  depth: int = 0, session_id: str | None = None, mission_id: str | None = None) -> Run:
        """One agent run through the agent graph: model -> tools -> model ... until it answers or hands off.

        Inside a mission node, the agent graph inherits the mission's checkpointer, so every step of
        this run is saved and a resumed task continues from its last finished step.
        """
        with session() as s:
            team = list(s.exec(select(Agent).where(Agent.room_id == agent.room_id)).all())
        boxes = rag.allowed_boxes(agent.id)
        has_reports = any(a.parent_id == agent.id for a in team)
        replan = mode == "synthesize" and task is not None and task.rounds < settings.max_rounds
        tools = {t.name: t for t in tools_for(agent, mode, depth, bool(boxes), has_reports, replan=replan)}
        server_notes = []
        if mode != "synthesize":  # tools from the MCP servers this agent was granted
            mcp_tools, server_notes = await mcp.tools_for_agent(agent.id)
            tools |= {t.name: t for t in mcp_tools}
        creds = llm.creds(agent.user_id)  # raises llm.MissingKey if the user has not added a key
        seed = f"{task.id}:{mode}:{agent.id}" if task else None
        model, tier, routed_by = router.pick(agent, text, creds, seed=seed)
        await llm.models()  # price list, for runs where OpenRouter does not report cost
        chat = llm.chat_model(creds.key, model)
        if tools:
            chat = chat.bind_tools([t.spec for t in tools.values()])
        ctx = Ctx(rt=self, creds=creds, agent=agent, text=text, mode=mode, task=task, mission_id=mission_id, depth=depth)
        context = engine.AgentContext(rt=self, ctx=ctx, chat=chat, model=model, tools=tools)
        start = {
            "messages": [SystemMessage(self._system_prompt(agent, mode, team, boxes, (settings.max_rounds - task.rounds) if replan else 0) + "".join(
                             f"\n\nNote: {n} Its tools are unavailable for this run." for n in server_notes)),
                         *convert_to_messages(list(history)),
                         HumanMessage(text)],
            "steps": 0, "handed_off": False, "spawned": [], "usage": {"input": 0, "output": 0, "cost": 0.0},
        }
        config = {"recursion_limit": 2 * settings.max_steps + 5, "run_name": f"{agent.name} · {mode}"}
        if not _inside_graph():  # a mission passes its callbacks down; a standalone run brings its own
            config["callbacks"] = telemetry.callbacks()

        started = time.monotonic()
        self.active[agent.id] = self.active.get(agent.id, 0) + 1
        try:
            attrs = telemetry.trace_attrs(
                user_id=agent.user_id, session_id=session_id or f"chat-{agent.id}",
                tags=[f"agent:{agent.name}", f"tier:{tier}", f"mode:{mode}", f"router:{routed_by}"],
                trace_name=f"{agent.name} · {mode}", metadata={"model": model, "task_id": task.id if task else ""},
            ) if depth == 0 else _null()  # a consult nests inside the caller's trace
            with attrs, telemetry.observation(agent.name, as_type="agent", input=text,
                                              metadata={"mode": mode, "tier": tier}) as root:
                out = await engine.agent_graph.ainvoke(start, config, context=context)
                final = engine.final_text(out)
                root.update(output=final)
                trace_id = telemetry.current_trace_id()
            ctx.spawned, ctx.handed_off, ctx.usage = out["spawned"], out["handed_off"], out["usage"]
            log_id = None
            if depth == 0:  # a consult is billed to the run that asked (see tools.message_agent)
                log = RunLog(user_id=agent.user_id, agent_id=agent.id, task_id=task.id if task else None,
                             trace_id=trace_id, mode=mode, tier=tier, routed_by=routed_by, model=model,
                             text=text[:2000], input_tokens=ctx.usage["input"], output_tokens=ctx.usage["output"],
                             cost=ctx.usage["cost"], latency=time.monotonic() - started)
                with quick() as s:
                    s.add(log)
                    s.commit()
                log_id = log.id
            return Run(final, trace_id, ctx, log_id)
        finally:
            self.active[agent.id] -= 1
            self.set_state(agent, "idle" if self.active[agent.id] == 0 else "thinking")

    # ------------------------------ user-facing entry point ------------------------------

    def _history(self, user_id: str, agent_id: str, limit: int = 12) -> list[dict]:
        """The recent conversation with this agent, sent as context with each new message. It starts
        after the latest "new conversation" marker, so earlier messages are not sent."""
        with session() as s:
            between = or_((Message.sender == "user") & (Message.recipient == agent_id),
                          (Message.sender == agent_id) & (Message.recipient == "user"))
            started = s.exec(select(Message.created_at).where(Message.user_id == user_id, Message.kind == "reset", between)
                             .order_by(Message.created_at.desc())).first()
            query = select(Message).where(Message.user_id == user_id, Message.kind.in_(["chat", "report"]), between)
            if started:
                query = query.where(Message.created_at > started)
            msgs = s.exec(query.order_by(Message.created_at.desc()).limit(limit)).all()
        return [{"role": "user" if m.sender == "user" else "assistant", "content": m.content} for m in reversed(msgs)]

    def new_conversation(self, agent: Agent) -> Message:
        """Start a fresh conversation with this agent: earlier messages stay visible but are no longer sent."""
        return self.say(agent, "user", agent.id, "reset", "New conversation")

    async def chat(self, agent: Agent, content: str) -> Message:
        """The user messages any agent and gets one reply. Work the agent delegates runs as a mission
        graph in the background."""
        history = self._history(agent.user_id, agent.id)
        self.say(agent, "user", agent.id, "chat", content)
        mission_id = new_id()
        try:
            run = await self.run(agent, content, mode="chat", history=history,
                                 session_id=mission_id, mission_id=mission_id)
        except Exception as e:
            return self.say(agent, agent.id, "user", "chat", llm.friendly_error(e))
        mission = run.ctx.task
        if mission:
            mission.trace_id = run.trace_id
        reply = self.say(agent, agent.id, "user", "chat", run.text,
                         task_id=mission.id if mission else None, trace_id=run.trace_id)
        if mission:
            mission.status = "waiting"
            self.save_task(mission)
            status = {mission.id: "waiting", **{t: "pending" for t in run.ctx.spawned}}
            self.submit({"op": "start", "mission_id": mission.id, "state": {"root": mission.id, "status": status}})
        return reply

    # ------------------------------ missions ------------------------------

    async def drive(self, mission_id: str, start: dict | Command | None) -> None:
        """Run (start=initial state), resume (start=None) or answer an approval (start=Command(resume=...))
        on a mission graph until it ends, fails, or stops to ask the user something.

        On failure the graph is left paused at its last checkpoint: work that finished stays finished,
        and retry() resumes from exactly there.
        """
        graph = engine.mission_graph()
        lock = bus.mission_lock(mission_id) if bus.enabled() else self.mission_locks.setdefault(mission_id, asyncio.Lock())
        async with lock:
            try:
                result = await graph.ainvoke(start, engine.mission_config(mission_id), context=engine.MissionContext(rt=self))
            except Exception as e:
                self._paused(mission_id, e)
                return
        asks = result.get("__interrupt__") if isinstance(result, dict) else None
        if asks:
            self._ask(mission_id, asks)

    def _ask(self, mission_id: str, interrupts) -> None:
        """The mission stopped for approvals: record each one (once) and tell the user."""
        with session() as s:
            mission = s.get(Task, mission_id)
            known = set(s.exec(select(Approval.id).where(Approval.mission_id == mission_id)).all())
            names = {a.id: a.name for a in s.exec(select(Agent).where(Agent.room_id == mission.room_id)).all()}
        for i in interrupts:
            v = i.value or {}
            if i.id in known:
                continue
            with session() as s:
                s.add(Approval(id=i.id, user_id=mission.user_id, room_id=mission.room_id, mission_id=mission_id,
                               task_id=v.get("task_id"), agent_id=v.get("agent_id", ""), tool=v.get("tool", "?"),
                               args=v.get("args") or {}))
                s.commit()
            who = names.get(v.get("agent_id"), "An agent")
            self.say(mission, mission.assignee_id, "user", "approval",
                     f"**Approval needed:** {who} wants to use `{v.get('tool')}`. Approve or reject it at the top of the screen.",
                     task_id=v.get("task_id"))
        self.publish(mission.user_id, {"type": "refresh"})

    def decide(self, approval: Approval, approve: bool, note: str = "") -> None:
        """The user answered: record it and resume the mission from where it stopped."""
        approval.status, approval.note = ("approved" if approve else "rejected"), note
        with session() as s:
            s.merge(approval)
            s.commit()
        if approval.task_id:
            with session() as s:
                task = s.get(Task, approval.task_id)
            if task and task.status == "needs_approval":
                task.status = "in_progress"
                self.save_task(task)
        self.submit({"op": "answer", "mission_id": approval.mission_id,
                     "resume": {approval.id: {"approve": approve, "note": note}}})

    def _paused(self, mission_id: str, error: BaseException) -> None:
        with session() as s:
            mission = s.get(Task, mission_id)
            tree = self._tree(s, mission_id)
            owner = s.get(Agent, mission.assignee_id)
        for t in tree:
            if t.status == "in_progress":  # cancelled when a sibling failed; it resumes with the rest
                t.status = "pending"
                self.save_task(t)
        failed = [t for t in tree if t.status == "failed" and t.id != mission_id]
        lines = [f"- **{t.title}**: {t.result}" for t in failed] or [f"- {llm.friendly_error(error)}"]
        mission.status = "paused"
        mission.result = "Paused. This could not be finished:\n" + "\n".join(lines) + \
            "\n\nFinished work is kept. Press **Retry** on this task (or ask me to try again) to continue from here."
        self.save_task(mission)
        if owner:
            self.say(mission, owner.id, mission.created_by, "report", mission.result, task_id=mission.id)

    def _tree(self, s, root_id: str) -> list[Task]:
        """The root task and all its descendants."""
        out, frontier = [], [root_id]
        while frontier:
            rows = s.exec(select(Task).where(Task.id.in_(frontier))).all()
            out += rows
            frontier = list(s.exec(select(Task.id).where(Task.parent_id.in_([r.id for r in rows]))).all())
        return out

    def dependencies(self, task_id: str) -> list[str]:
        with session() as s:
            task = s.get(Task, task_id)
        return list(task.depends_on or []) if task else []

    def children(self, task_id: str) -> list[str]:
        with session() as s:
            return list(s.exec(select(Task.id).where(Task.parent_id == task_id)).all())

    def _root_id(self, task: Task) -> str:
        with session() as s:
            while task.parent_id:
                task = s.get(Task, task.parent_id)
        return task.id

    async def work_on(self, task_id: str) -> dict[str, str]:
        """The mission graph's run_task node: one agent works one task. Returns status changes."""
        with session() as s:
            task = s.get(Task, task_id)
            agent = s.get(Agent, task.assignee_id)
        async with self.locks.setdefault(agent.id, asyncio.Lock()):  # one task at a time per agent
            task.status = "in_progress"
            self.save_task(task)
            self._hand_over(task)
            try:
                run = await self.run(agent, self._task_prompt(task), mode="task", task=task,
                                     session_id=self._root_id(task))
            except GraphBubbleUp:  # stopped to ask the user (an approval); not a failure
                task.status = "needs_approval"
                self.save_task(task)
                raise
            except Exception as e:
                task.status, task.result = "failed", llm.friendly_error(e)
                self.save_task(task)
                raise  # transient errors are retried by the graph's RetryPolicy; others pause the mission
        task.trace_id = run.trace_id
        if run.ctx.handed_off:  # handoff_task already reassigned it; the new owner picks it up next
            self.save_task(task)
            return {task.id: "pending"}
        if run.ctx.spawned:     # a lead delegated further: it waits for its reports
            task.status = "waiting"
            self.save_task(task)
            return {task.id: "waiting", **{t: "pending" for t in run.ctx.spawned}}
        await self._finish(task, agent, run.text, run)
        return {task.id: "done"}

    def _hand_over(self, task: Task) -> None:
        """Make the hand-over between dependent tasks visible: each task this one waited for 'sends' its
        result to this task's agent (shown in Comms and as a letter in the room). Posted once, so a
        resumed task does not repeat it."""
        if not task.depends_on:
            return
        with session() as s:
            sent = set(s.exec(select(Message.sender).where(Message.task_id == task.id, Message.kind == "handover")).all())
            deps = s.exec(select(Task).where(Task.id.in_(task.depends_on))).all()
        for d in deps:
            if d.assignee_id not in sent:
                content = f"{d.title}\n\n{d.result}"
                self.say(task, d.assignee_id, task.assignee_id, "handover", content, task_id=task.id)

    def _task_prompt(self, task: Task) -> str:
        """The task as its agent sees it, with the full results of any tasks it waited for."""
        text = f"Task: {task.title}\n\n{task.brief}"
        if task.depends_on:
            with session() as s:
                deps = s.exec(select(Task).where(Task.id.in_(task.depends_on))).all()
                names = {a.id: a.name for a in s.exec(select(Agent).where(Agent.room_id == task.room_id)).all()}
            text += "\n\nResults from teammates that this task builds on:\n\n" + "\n\n".join(
                f"### {names.get(d.assignee_id, '?')} — {d.title}\n{d.result}" for d in deps)
        return text

    async def synthesize(self, task_id: str) -> dict[str, str]:
        """The mission graph's synthesize node: every subtask is finished; the owner writes the answer."""
        with session() as s:
            parent = s.get(Task, task_id)
            agent = s.get(Agent, parent.assignee_id)
            children = s.exec(select(Task).where(Task.parent_id == task_id).order_by(Task.created_at)).all()
            names = {a.id: a.name for a in s.exec(select(Agent).where(Agent.room_id == parent.room_id)).all()}
        parent.status = "in_progress"
        self.save_task(parent)
        results = "\n\n".join(f"### {names.get(c.assignee_id, '?')} — {c.title} [{c.status}]\n{c.result}" for c in children)
        text = f"Original request:\n{parent.brief}\n\nResults from your team:\n\n{results}"
        try:
            run = await self.run(agent, text, mode="synthesize", task=parent, session_id=self._root_id(parent))
        except GraphBubbleUp:
            raise
        except Exception as e:
            parent.status, parent.result = "failed", llm.friendly_error(e)
            self.save_task(parent)
            raise
        if run.ctx.spawned:  # the owner started another round of work instead of answering
            parent.rounds += 1
            parent.status = "waiting"
            self.save_task(parent)
            return {parent.id: "waiting", **{t: "pending" for t in run.ctx.spawned}}
        await self._finish(parent, agent, run.text, run)
        return {parent.id: "done"}

    async def _finish(self, task: Task, agent: Agent, text: str, run: Run) -> None:
        task.status, task.result = "done", text
        self.save_task(task)
        if run.ctx.creds.judge_enabled:
            self._bg(self._judge(task, run), fresh_context=True)
        to_user = task.created_by == "user"
        self.say(task, agent.id, task.created_by, "report" if to_user else "result", text,
                 task_id=task.id, trace_id=run.trace_id)

    def retry(self, task: Task) -> int:
        """Continue a paused mission from its last checkpoint. Only the work that failed runs again,
        from the step it failed on; finished work keeps its results. Returns how many tasks failed."""
        root_id = self._root_id(task)
        with session() as s:
            tree = self._tree(s, root_id)
        failed = [t for t in tree if t.status in ("failed", "paused")]
        for t in tree:
            if t.status in ("failed", "paused"):
                t.status = "waiting" if t.id == root_id else "pending"
                self.save_task(t)
        self.submit({"op": "resume", "mission_id": root_id})
        return len([t for t in failed if t.id != root_id]) or len(failed)

    async def _resume(self, mission_id: str) -> None:
        snapshot = await engine.mission_graph().aget_state(engine.mission_config(mission_id))
        if snapshot.next:
            await self.drive(mission_id, None)  # the normal case: continue from the saved checkpoint
            return
        # No checkpoint to continue from (a mission from before the graph engine existed, or one whose
        # graph had ended): rebuild the schedule from the task rows. Finished tasks are not redone.
        with session() as s:
            tree = self._tree(s, mission_id)
        status = {t.id: "done" if t.status == "done" else "pending" for t in tree}
        parents = {t.parent_id for t in tree if t.parent_id}
        for t in tree:
            unfinished_kids = t.id in parents and any(status[c.id] != "done" for c in tree if c.parent_id == t.id)
            if unfinished_kids or t.id == mission_id:
                status[t.id] = "waiting"
        await self.drive(mission_id, {"root": mission_id, "status": status})

    def resume_unfinished(self) -> int:
        """On startup: continue every mission that was running when the server stopped."""
        with session() as s:
            ids = s.exec(select(Task.id).where(Task.parent_id == None,  # noqa: E711
                                               Task.status.in_(["pending", "in_progress", "waiting"]))).all()
        # A mission waiting on an approval resumes too: it stops again at the same question (recorded once).
        for mission_id in ids:
            self.run_job({"op": "resume", "mission_id": mission_id})
        return len(ids)

    async def _judge(self, task: Task, run: Run) -> None:
        """Online eval: score a finished task. The score goes on the Langfuse trace and on the RunLog
        row, where it becomes a training example for the learned router."""
        creds = run.ctx.creds
        try:
            with telemetry.trace_attrs(user_id=task.user_id, session_id=self._root_id(task), tags=["judge"], trace_name="judge"):
                request = task.title + "\n\n" + task.brief
                value, reason = await judge(creds.key, creds.tiers["balanced"], request, task.result)
        except Exception:
            return  # judging is best-effort; never let it break the mission
        if value is None:
            return
        telemetry.score(run.trace_id, "task_quality" if task.parent_id else "mission_quality", value, comment=reason)
        with session() as s:
            log = s.get(RunLog, run.log_id) if run.log_id else None
            if log:
                log.score = value
                s.add(log)
                s.commit()


def _inside_graph() -> bool:
    try:
        get_config()
        return True
    except RuntimeError:
        return False


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


runtime = Runtime()
