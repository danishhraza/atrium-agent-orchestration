"""The LangGraph engine: two graphs and the checkpointer that makes them durable.

1. The AGENT graph is one agent working: call the model, run the tools it asked for, repeat.

       START -> model -> (tool calls?) -> tools -> (handed off?) -> END
                  ^                         |
                  +-------------------------+

2. The MISSION graph runs a whole delegated request, as a scheduler over the task tree:

       START -> dispatch -> Send(run_task, t) for every pending task whose wait_for tasks are done (in parallel)
                    ^       Send(synthesize, t) for every task whose subtasks are all finished
                    |                 |
                    +-----------------+   until the mission's root task is done

   run_task runs the task's agent through the agent graph. That agent may finish, hand the task
   to a teammate (it goes back to pending with a new owner) or, if it is a lead, delegate further
   (its subtasks become pending and it waits for them).

Durability. The mission graph is compiled with a checkpointer and runs on thread_id = mission id.
State is saved after every step, including every model call and tool call inside each agent (the
agent graph runs as a subgraph and inherits the checkpointer). So when something fails:
  - parallel tasks that already finished keep their results
  - the failed task resumes from its last finished step, not from the beginning
  - a server restart resumes unfinished missions where they stopped
A task still running at the moment a sibling fails is cancelled, and redoes the step it was on.

Checkpointer backends: Postgres in production (the same database as the app), SQLite locally,
in-memory in tests.
"""
import asyncio
import operator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage, message_chunk_to_message
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.config import get_config
from langgraph.constants import CONFIG_KEY_CHECKPOINTER
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.runtime import Runtime
from langgraph.types import RetryPolicy, Send, interrupt

from . import llm, telemetry
from .config import settings

# ====================================================================================
# Checkpointer
# ====================================================================================

checkpointer: BaseCheckpointSaver | None = None


def _threaded_postgres_saver():
    """The synchronous Postgres saver, with its async methods run in worker threads.

    LangGraph also ships an async Postgres saver, but psycopg's async mode cannot run on the
    ProactorEventLoop that uvicorn uses on Windows. Running the sync saver in threads works on every
    platform; the cost (a thread hop per checkpoint) is negligible next to a model call.
    """
    from langgraph.checkpoint.postgres import PostgresSaver

    class ThreadedPostgresSaver(PostgresSaver):
        async def aget_tuple(self, config):
            return await asyncio.to_thread(self.get_tuple, config)

        async def alist(self, config, *, filter=None, before=None, limit=None):
            for item in await asyncio.to_thread(lambda: list(self.list(config, filter=filter, before=before, limit=limit))):
                yield item

        async def aput(self, config, checkpoint, metadata, new_versions):
            return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

        async def aput_writes(self, config, writes, task_id, task_path=""):
            return await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

        async def adelete_thread(self, thread_id):
            return await asyncio.to_thread(self.delete_thread, thread_id)

    return ThreadedPostgresSaver


@asynccontextmanager
async def open_checkpointer():
    """Open the checkpointer for the app's lifetime. Checkpoint tables are created by the saver itself
    (they are LangGraph's, not part of our Alembic schema)."""
    global checkpointer
    url = settings.db_url
    if url.startswith("postgresql"):
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        conninfo = url.replace("postgresql+psycopg://", "postgresql://", 1)
        # prepare_threshold=0: no server-side prepared statements, so poolers (Supabase, Neon) work.
        pool = ConnectionPool(conninfo, min_size=1, max_size=8, open=True,
                              kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
        try:
            saver = _threaded_postgres_saver()(pool)
            await asyncio.to_thread(saver.setup)
            checkpointer = saver
            yield saver
        finally:
            checkpointer = None
            pool.close()
    else:
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        async with AsyncSqliteSaver.from_conn_string(f"{settings.data_dir}/checkpoints.sqlite") as saver:
            checkpointer = saver
            try:
                yield saver
            finally:
                checkpointer = None


# ====================================================================================
# The agent graph
# ====================================================================================

def _add_usage(a: dict | None, b: dict | None) -> dict:
    a, b = a or {}, b or {}
    return {k: (a.get(k) or 0) + (b.get(k) or 0) for k in ("input", "output", "cost")}


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int                                    # model calls so far
    handed_off: bool                              # the agent passed its task to a teammate
    spawned: Annotated[list[str], operator.add]   # subtasks this agent delegated
    usage: Annotated[dict, _add_usage]            # tokens and USD, including consulted teammates


@dataclass
class AgentContext:
    """Everything one agent run needs that is not saved in the checkpoint. It is rebuilt on resume."""
    rt: Any                  # runtime.Runtime, for live events
    ctx: Any                 # tools.Ctx, what tools may touch
    chat: Any                # the chat model, with this agent's tools bound
    model: str               # OpenRouter model id, for pricing
    tools: dict = field(default_factory=dict)


async def call_model(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
    rc = runtime.context
    rc.rt.set_state(rc.ctx.agent, "thinking", rc.ctx.mode)
    # Stream the reply: each piece of text goes to the browser as it arrives, and the pieces are summed
    # back into one complete message (tool calls and token usage included) for the graph state.
    reply = None
    async for piece in rc.chat.astream(state["messages"]):
        reply = piece if reply is None else reply + piece
        text = piece.content if isinstance(piece.content, str) else llm.text_of(piece)
        if text:
            rc.rt.stream(rc.ctx.agent, text)
    if reply is None:
        raise RuntimeError("The model returned an empty response.")
    reply = message_chunk_to_message(reply)
    return {"messages": [reply], "steps": state.get("steps", 0) + 1, "usage": llm.usage_of(reply, rc.model)}


def can_pause() -> bool:
    """True inside a checkpointed run (a mission), where interrupt() can pause and later resume."""
    try:
        return bool(get_config().get("configurable", {}).get(CONFIG_KEY_CHECKPOINTER))
    except RuntimeError:
        return False


NOT_PAUSABLE = ("This tool needs the user's approval, and approval can only be given for work running as a "
                "task. Tell the user what you wanted to do; they can ask for it as a task to approve it.")


def ask_approvals(rc: "AgentContext", calls: list[dict]) -> dict[str, dict]:
    """Ask the user about every call that needs approval, BEFORE any tool in this step runs.

    interrupt() pauses the mission; when the user answers, this step restarts from the top and each
    interrupt() returns the user's answer instead of pausing. Asking first means a tool that already ran
    is never run a second time on that restart.
    """
    decisions = {}
    for call in calls:
        tool = rc.tools.get(call["name"])
        if not (tool and tool.needs_approval):
            continue
        if not can_pause():
            decisions[call["id"]] = {"approve": False, "note": NOT_PAUSABLE}
            continue
        ctx = rc.ctx
        decisions[call["id"]] = interrupt({
            "tool": call["name"], "args": call["args"], "agent_id": ctx.agent.id,
            "task_id": ctx.task.id if ctx.task else None,
        }) or {}
    return decisions


async def call_tools(state: AgentState, runtime: Runtime[AgentContext]) -> dict:
    """Run every tool the model asked for. Tool errors go back to the model as text so it can recover."""
    rc = runtime.context
    calls = state["messages"][-1].tool_calls
    decisions = ask_approvals(rc, calls)
    ctx = rc.ctx
    ctx.spawned, ctx.handed_off = list(state.get("spawned") or []), False
    before = len(ctx.spawned)
    ctx.usage = {"input": 0, "output": 0, "cost": 0.0}
    results = []
    for call in calls:
        rc.rt.set_state(ctx.agent, "tool", call["name"])
        tool = rc.tools.get(call["name"])
        decision = decisions.get(call["id"])
        with telemetry.observation(call["name"], as_type="tool", input=call["args"]) as obs:
            if decision is not None and not decision.get("approve"):
                out = decision.get("note") or "The user declined this action."
                if not out.startswith("This tool needs"):
                    out = f"The user declined this action. Their note: {out}" if decision.get("note") else out
            else:
                try:
                    out = await tool.fn(ctx, **call["args"]) if tool else f"Error: there is no tool called {call['name']}."
                except Exception as e:
                    out = f"Error: {type(e).__name__}: {e}"
            obs.update(output=out)
        results.append(ToolMessage(content=out, tool_call_id=call["id"], name=call["name"]))
    return {"messages": results, "spawned": ctx.spawned[before:], "handed_off": ctx.handed_off, "usage": ctx.usage}


def after_model(state: AgentState) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls and state["steps"] < settings.max_steps:
        return "tools"
    return END


def after_tools(state: AgentState) -> str:
    return END if state.get("handed_off") else "model"


def _build_agent_graph():
    g = StateGraph(AgentState, context_schema=AgentContext)
    g.add_node("model", call_model)
    g.add_node("tools", call_tools)
    g.add_edge(START, "model")
    g.add_conditional_edges("model", after_model, ["tools", END])
    g.add_conditional_edges("tools", after_tools, ["model", END])
    # No checkpointer here: run inside a mission node it inherits the mission's checkpointer, and a
    # chat turn or a consult run on its own is short and simply not persisted.
    return g.compile(name="agent")


agent_graph = _build_agent_graph()


def final_text(state: dict) -> str:
    if state.get("handed_off"):
        return "Handed off."
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and not last.tool_calls:
        return llm.text_of(last)
    return "I ran out of steps before finishing this."


# ====================================================================================
# The mission graph
# ====================================================================================

def _merge(a: dict | None, b: dict | None) -> dict:
    return {**(a or {}), **(b or {})}


class MissionState(TypedDict):
    root: str                                # the mission's root task id
    status: Annotated[dict[str, str], _merge]  # task id -> pending | waiting | done | failed


@dataclass
class MissionContext:
    rt: Any  # runtime.Runtime: run_task / synthesize / children are implemented there, next to the DB


TERMINAL = ("done", "failed")
RETRY_INTERVAL = 2.0  # seconds before the first automatic retry of a transient error


async def dispatch(state: MissionState) -> dict:
    return {}  # the join point: every parallel branch flows back here, then route() decides what is next


def route(state: MissionState, runtime: Runtime[MissionContext]) -> list[Send] | str:
    status = state["status"]
    if status.get(state["root"]) in TERMINAL:
        return END
    rt = runtime.context.rt
    # A pending task runs once every task it waits for is done (most wait for nothing).
    sends = [Send("run_task", {"task_id": t}) for t, s in status.items()
             if s == "pending" and all(status.get(d) == "done" for d in rt.dependencies(t))]
    for t, s in status.items():
        if s == "waiting":
            kids = rt.children(t)
            if kids and all(status.get(k) in TERMINAL for k in kids):
                sends.append(Send("synthesize", {"task_id": t}))
    return sends or END


async def run_task(arg: dict, runtime: Runtime[MissionContext]) -> dict:
    return {"status": await runtime.context.rt.work_on(arg["task_id"])}


async def synthesize(arg: dict, runtime: Runtime[MissionContext]) -> dict:
    return {"status": await runtime.context.rt.synthesize(arg["task_id"])}


def _build_mission_graph(saver: BaseCheckpointSaver | None):
    retry = RetryPolicy(max_attempts=3, initial_interval=RETRY_INTERVAL, retry_on=llm.is_transient)
    g = StateGraph(MissionState, context_schema=MissionContext)
    g.add_node("dispatch", dispatch)
    g.add_node("run_task", run_task, retry_policy=retry)
    g.add_node("synthesize", synthesize, retry_policy=retry)
    g.add_edge(START, "dispatch")
    g.add_conditional_edges("dispatch", route, ["run_task", "synthesize", END])
    g.add_edge("run_task", "dispatch")
    g.add_edge("synthesize", "dispatch")
    return g.compile(checkpointer=saver, name="mission")


_mission_graphs: dict[int, Any] = {}


def mission_graph():
    """The mission graph bound to the current checkpointer (compiled once per checkpointer)."""
    if checkpointer is None:
        raise RuntimeError("The checkpointer is not open: missions need it (see open_checkpointer).")
    key = id(checkpointer)
    if key not in _mission_graphs:
        _mission_graphs.clear()
        _mission_graphs[key] = _build_mission_graph(checkpointer)
    return _mission_graphs[key]


def mission_config(mission_id: str) -> dict:
    return {"configurable": {"thread_id": mission_id}, "recursion_limit": 500,
            "callbacks": telemetry.callbacks()}
