"""MCP tool servers: give agents tools from any Model Context Protocol server.

The access model mirrors knowledge boxes. A user adds servers to their account (from the shelf below,
or any URL), and grants each agent the servers it may use (AgentMcp). An agent only ever sees tools
from servers it was granted.

At run time each granted server's tools are fetched with langchain-mcp-adapters (as LangChain tools)
and wrapped into the same Tool shape as the built-in tools, so the agent graph treats them alike.
Tool names get a server prefix ("parallel__web_search") so two servers can both have "search".
"""
import asyncio
import json
import re
import time
from urllib.parse import urlparse

from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from sqlmodel import select

from . import security
from .db import AgentMcp, McpServer, session
from .tools import Tool, _is_public

# The shelf: servers vetted to work with no setup. Anything else can be added by URL.
CATALOG = [
    {"id": "parallel-search", "name": "Parallel web search", "url": "https://search.parallel.ai/mcp",
     "description": "Search the web and read pages. Free, no key needed (rate-limited).",
     "docs": "https://parallel.ai"},
    {"id": "exa-search", "name": "Exa web search", "url": "https://mcp.exa.ai/mcp",
     "description": "Search the web and read pages. Free tier, no key needed for light use.",
     "docs": "https://exa.ai"},
]

CACHE_SECONDS = 300
CONNECT_TIMEOUT = 20
MAX_RESULT_CHARS = 12000
_cache: dict[str, tuple[float, list[BaseTool]]] = {}


class McpError(Exception):
    """A server could not be added or reached. The message is safe to show the user."""


def check_url(url: str) -> str:
    """Only public https servers: agents act on untrusted text, so they must never reach your network."""
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise McpError("The server URL must start with https://")
    if not _is_public(parsed.hostname):
        raise McpError("That address is not a public server (private and local addresses are not allowed).")
    return url


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:20] or "server"


def _connection(server: McpServer) -> dict:
    headers = json.loads(security.decrypt(server.headers)) if server.headers else None
    return {"transport": "streamable_http", "url": server.url, "headers": headers or None, "timeout": CONNECT_TIMEOUT}


async def fetch_tools(server: McpServer, fresh: bool = False) -> list[BaseTool]:
    """The server's tools as LangChain tools, cached for a few minutes."""
    hit = _cache.get(server.id)
    if hit and not fresh and time.monotonic() - hit[0] < CACHE_SECONDS:
        return hit[1]
    client = MultiServerMCPClient({slug(server.name): _connection(server)})
    try:
        tools = await asyncio.wait_for(client.get_tools(), CONNECT_TIMEOUT + 10)
    except Exception as e:
        inner = getattr(e, "exceptions", None)  # the MCP client wraps connection errors in an ExceptionGroup
        cause = inner[0] if inner else e
        raise McpError(f"Could not reach {server.name}: {type(cause).__name__}: {str(cause)[:200]}") from e
    _cache[server.id] = (time.monotonic(), tools)
    return tools


def forget(server_id: str) -> None:
    _cache.pop(server_id, None)


def _as_text(out) -> str:
    """MCP tools return content blocks; the model gets their text."""
    if isinstance(out, tuple):  # content_and_artifact
        out = out[0]
    if isinstance(out, list):
        out = "\n\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in out)
    text = str(out)
    return text if len(text) <= MAX_RESULT_CHARS else text[:MAX_RESULT_CHARS] + "\n\n[result truncated]"


def wrap(server: McpServer, tool: BaseTool) -> Tool:
    """An MCP tool in the shape of our own tools (see tools.Tool)."""
    spec = convert_to_openai_tool(tool)
    name = f"{slug(server.name)}__{tool.name}"[:64]
    spec["function"]["name"] = name

    async def call(ctx, **args) -> str:
        return _as_text(await tool.ainvoke(args))

    return Tool(name=name, description=spec["function"].get("description", ""), params={}, required=[],
                fn=call, raw_spec=spec, needs_approval=server.require_approval)


def servers_for(agent_id: str) -> list[McpServer]:
    with session() as s:
        ids = s.exec(select(AgentMcp.server_id).where(AgentMcp.agent_id == agent_id)).all()
        return list(s.exec(select(McpServer).where(McpServer.id.in_(ids))).all()) if ids else []


async def tools_for_agent(agent_id: str) -> tuple[list[Tool], list[str]]:
    """Every tool from the servers this agent was granted, plus a note for each server that is down.
    One server failing never stops the agent: it just works without that server's tools."""
    tools, problems = [], []
    for server in servers_for(agent_id):
        try:
            tools += [wrap(server, t) for t in await fetch_tools(server)]
        except McpError as e:
            problems.append(str(e))
    return tools, problems
