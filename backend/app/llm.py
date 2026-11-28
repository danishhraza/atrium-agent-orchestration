"""Model access: every call goes to OpenRouter, using the calling user's own key.

The chat client is LangChain's ChatOpenAI pointed at OpenRouter's OpenAI-compatible endpoint, so the
agent graphs (engine.py) get standard LangChain messages, tool calling and Langfuse callbacks.
Model ids are OpenRouter slugs such as "anthropic/claude-sonnet-5.5" or "openai/gpt-5.6-terra".
"""
import time
from dataclasses import dataclass

import httpx
import openai
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, convert_to_messages
from langchain_openai import ChatOpenAI

from . import security
from .config import TIERS, settings
from .db import User, session

OPENROUTER = "https://openrouter.ai/api/v1"


class MissingKey(Exception):
    """The user has not saved an OpenRouter key yet."""


@dataclass
class Creds:
    """What a run needs to know about the user it runs for."""
    user_id: str
    key: str
    tiers: dict[str, str]
    judge_enabled: bool
    router_mode: str
    explore_rate: float


def creds(user_id: str) -> Creds:
    with session() as s:
        user = s.get(User, user_id)
    key = security.decrypt(user.openrouter_key) if user and user.openrouter_key else ""
    if not key:
        raise MissingKey("Add your OpenRouter API key in Settings to wake your team up.")
    tiers = {t: getattr(user, f"tier_{t}") or settings.default_tiers[t] for t in TIERS}
    return Creds(user_id, key, tiers, user.judge_enabled, user.router_mode, user.explore_rate)


async def check_key(key: str) -> bool:
    """Ask OpenRouter whether a key is valid, before we store it."""
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(f"{OPENROUTER}/key", headers={"Authorization": f"Bearer {key}"})
    return resp.status_code == 200


def chat_model(key: str, model: str) -> BaseChatModel:
    """The chat model for one run. Tests replace this function with a scripted model."""
    return ChatOpenAI(
        model=model, api_key=key, base_url=OPENROUTER, max_tokens=8000, max_retries=2, timeout=300,
        stream_usage=True,  # token counts on streamed replies (only on by default for OpenAI's own URL)
        # Ask OpenRouter to report what the call cost, so spend is exact rather than estimated.
        extra_body={"usage": {"include": True}},
        default_headers={"X-Title": "Atrium"},
    )


# ------------------------------ prices and usage ------------------------------

_prices: dict = {"at": 0.0, "models": {}}


async def models() -> dict[str, dict]:
    """OpenRouter's public model list with per-token prices, cached for an hour."""
    if time.time() - _prices["at"] > 3600:
        async with httpx.AsyncClient(timeout=20) as client:
            data = (await client.get(f"{OPENROUTER}/models")).json()["data"]
        _prices["models"] = {m["id"]: m for m in data}
        _prices["at"] = time.time()
    return _prices["models"]


def usage_of(message: AIMessage, model: str) -> dict:
    """{input, output, cost} for one model response. Cost is what OpenRouter billed, or (if it did not
    say) tokens times the model's listed price."""
    meta = message.usage_metadata or {}
    tin, tout = meta.get("input_tokens", 0), meta.get("output_tokens", 0)
    cost = (message.response_metadata.get("token_usage") or {}).get("cost")
    if cost is None:
        price = (_prices["models"].get(model) or {}).get("pricing") or {}
        cost = tin * float(price.get("prompt", 0)) + tout * float(price.get("completion", 0))
    return {"input": tin, "output": tout, "cost": float(cost)}


async def complete(key: str, model: str, messages: list[dict], name: str = "llm") -> dict:
    """One plain completion with no tools (the judge and the router benchmark). Returns {content, usage}."""
    out = await chat_model(key, model).ainvoke(convert_to_messages(messages), config={"run_name": name})
    return {"content": text_of(out), "usage": usage_of(out, model)}


def text_of(message: AIMessage) -> str:
    """The text of a reply. Some providers return content as a list of blocks rather than a string."""
    if isinstance(message.content, str):
        return message.content
    return "".join(b.get("text", "") for b in message.content if isinstance(b, dict) and b.get("type") == "text")


async def embed(key: str, texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    async with httpx.AsyncClient(timeout=60) as client:
        for i in range(0, len(texts), 64):
            resp = await client.post(f"{OPENROUTER}/embeddings", headers={"Authorization": f"Bearer {key}"},
                                     json={"model": settings.embedding_model, "input": texts[i:i + 64]})
            resp.raise_for_status()
            out += [d["embedding"] for d in sorted(resp.json()["data"], key=lambda d: d["index"])]
    return out


# ------------------------------ errors ------------------------------

def is_transient(e: Exception) -> bool:
    """Worth retrying automatically: the network, a timeout, a rate limit or a provider outage.
    Not worth it: a bad key, no credit, an unknown model. Those need the user to act."""
    if isinstance(e, (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError)):
        return True
    return isinstance(e, openai.RateLimitError) and "credit" not in str(e).lower()


def friendly_error(e: BaseException) -> str:
    """Turn provider errors into something a user can act on."""
    if isinstance(e, MissingKey):
        return str(e)
    if isinstance(e, openai.AuthenticationError):
        return "OpenRouter rejected your API key. Check it in Settings."
    status = getattr(e, "status_code", None)
    if status == 402 or "credit" in str(e).lower():
        return ("Your OpenRouter key does not have enough credit for this request. Add credits at "
                "openrouter.ai/credits, then press Retry on the failed task (or ask to try again).")
    if isinstance(e, openai.RateLimitError):
        return "OpenRouter rate-limited this request. Try again shortly."
    if isinstance(e, openai.NotFoundError):
        return "That model id was not found on OpenRouter. Check the model tiers in Settings."
    return f"Something went wrong: {type(e).__name__}: {str(e)[:300]}"
