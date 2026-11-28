"""A scripted chat model, used only by the test-suite.

It is a real LangChain chat model (supports bind_tools and tool calls), so the LangGraph agent and
mission graphs run exactly as in production; only the replies are rule-based. Tests change behaviour by
replacing `respond`. The application itself has no mock mode.
"""
import json
import re
from typing import Any, ClassVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

USAGE = {"input": 10, "output": 5, "cost": 0.001}


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{4,}", text.lower()))


def say(content: str) -> dict:
    return {"content": content}


def call(tool: str, **args) -> dict:
    return {"tool": tool, "args": args}


def respond(messages: list[dict], tool_names: set[str]) -> dict:
    """The default script. `messages` are {role, content} dicts; returns say(...) or call(...)."""
    system = messages[0]["content"]
    if "You are grading" in system:
        return say('{"score": 0.9, "reason": "scripted"}')
    last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
    text = messages[last_user]["content"]
    results = [m["content"] for m in messages[last_user + 1:] if m["role"] == "tool"]
    if results:  # second turn: wrap up from what the tools returned
        return say("[fake] " + " | ".join(r[:400] for r in results))
    if "team_status" in tool_names and re.search(r"\b(status|update|pending|progress)\b", text.lower()):
        return call("team_status")
    if "delegate_task" in tool_names:
        roster = re.findall(r"^- (.+?) \(id: (\w+)\) — (.*)$", system, re.M)
        best = max(((len(_words(text) & _words(f"{n} {role}")), aid) for n, aid, role in roster), default=(0, ""))
        if best[0] > 0:
            return call("delegate_task", agent=best[1], title=text[:60], brief=text)
    if "search_knowledge" in tool_names:
        return call("search_knowledge", query=text[:300])
    return say(f"[fake] {text[:400]}")


async def before(messages: list[dict]) -> None:
    """Awaited before every reply. Tests replace it to make one agent wait for another."""


ROLES = {"system": "system", "human": "user", "ai": "assistant", "tool": "tool"}


class FakeChat(BaseChatModel):
    tool_names: list[str] = []
    calls: ClassVar[list] = []  # shared log of (system prompt, reply), for assertions across instances

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools: Any, **kwargs) -> "FakeChat":
        names = [t["function"]["name"] if isinstance(t, dict) else t.name for t in tools]
        return self.model_copy(update={"tool_names": names})

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        raise NotImplementedError("the agent graph calls ainvoke")

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        dicts = [{"role": ROLES.get(m.type, m.type), "content": m.content if isinstance(m.content, str) else str(m.content)}
                 for m in messages]
        await before(dicts)  # a test can hold a call back here, to control the order of parallel agents
        reply = respond(dicts, set(self.tool_names))  # looked up at call time, so tests can monkeypatch it
        self.calls.append((dicts[0]["content"], reply))
        meta = {"input_tokens": USAGE["input"], "output_tokens": USAGE["output"], "total_tokens": 15}
        if "tool" in reply or "tool_calls" in reply:
            pairs = reply.get("tool_calls") or [(reply["tool"], reply["args"])]
            calls = [{"name": n, "args": a, "id": f"call_{len(self.calls)}_{i}"} for i, (n, a) in enumerate(pairs)]
            msg = AIMessage(content="", tool_calls=calls,
                            usage_metadata=meta, response_metadata={"token_usage": {"cost": USAGE["cost"]}})
        else:
            msg = AIMessage(content=reply["content"], usage_metadata=meta, response_metadata={"token_usage": {"cost": USAGE["cost"]}})
        return ChatResult(generations=[ChatGeneration(message=msg)])


    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        """Stream like a real model: text word by word, tool calls in one piece, token usage at the end."""
        msg = (await self._agenerate(messages, stop, run_manager, **kwargs)).generations[0].message
        if msg.tool_calls:
            yield ChatGenerationChunk(message=AIMessageChunk(
                content="", usage_metadata=msg.usage_metadata, response_metadata=msg.response_metadata,
                tool_call_chunks=[{"name": tc["name"], "args": json.dumps(tc["args"]), "id": tc["id"], "index": i}
                                  for i, tc in enumerate(msg.tool_calls)]))
            return
        for word in re.split(r"(\s+)", msg.content):
            if word:
                yield ChatGenerationChunk(message=AIMessageChunk(content=word))
        yield ChatGenerationChunk(message=AIMessageChunk(content="", usage_metadata=msg.usage_metadata,
                                                         response_metadata=msg.response_metadata))


def chat_model(key: str, model: str) -> FakeChat:
    return FakeChat()


def tool_args(reply: dict) -> str:
    return json.dumps(reply.get("args", {}))
