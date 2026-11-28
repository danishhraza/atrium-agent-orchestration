"""Running in production: error tracking and per-user rate limits.

Sentry (ATRIUM_SENTRY_DSN): unhandled errors in the API and the workers are reported with their stack
trace. No personal data is sent (send_default_pii is off), and request bodies are not attached.

Rate limits: each user gets a budget per action per window (for example 20 chat messages a minute), so
one user cannot flood the server or run up a bill by accident. Counts live in Redis when it is
configured (shared by every web process), otherwise in this process's memory.
"""
import time
from collections import defaultdict, deque

from fastapi import Depends, HTTPException

from . import bus, security
from .config import settings


def init_sentry(component: str) -> None:
    if not settings.sentry_dsn:
        return
    import sentry_sdk

    sentry_sdk.init(dsn=settings.sentry_dsn, environment=settings.environment, send_default_pii=False,
                    traces_sample_rate=0.0, server_name=component)


_windows: dict[str, deque] = defaultdict(deque)


async def hit(key: str, limit: int, window: int) -> int:
    """Count one use of `key`. Returns seconds to wait if over the limit, else 0."""
    now = time.time()
    if bus.enabled():  # fixed window in Redis: shared across web processes
        slot = f"atrium:rl:{key}:{int(now // window)}"
        count = await bus.redis.incr(slot)
        if count == 1:
            await bus.redis.expire(slot, window)
        return int(window - now % window) + 1 if count > limit else 0
    q = _windows[key]  # sliding window in memory
    while q and q[0] <= now - window:
        q.popleft()
    if len(q) >= limit:
        return int(q[0] + window - now) + 1
    q.append(now)
    return 0


def rate_limit(action: str, limit, window: int = 60):
    """A FastAPI dependency: at most `limit` uses of `action` per user per `window` seconds.
    `limit` may be a function, read on every request (so a setting can change it)."""
    async def check(user: str = Depends(security.current_user)) -> None:
        wait = await hit(f"{user}:{action}", limit() if callable(limit) else limit, window)
        if wait:
            raise HTTPException(429, f"Too many requests. Try again in {wait} seconds.", headers={"Retry-After": str(wait)})
    return check
