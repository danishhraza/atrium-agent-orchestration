"""Redis: what the web process and worker processes share when they run separately.

Without ATRIUM_REDIS_URL nothing here is used: one process serves the API and runs missions, and live
events go straight to its WebSockets. With it:

  jobs     the web process queues mission work (start, resume, an approval answer) on a Redis list;
           worker processes (python -m app.worker) take jobs off it and run the mission graphs.
           Missions are checkpointed in the database, so any worker can pick up any mission.
  events   every live event (agent state, message, task, streamed text) is published on a Redis
           channel; each web process forwards it to the browsers connected to it.
  states   each agent's current state (asleep, thinking, ...) lives in a Redis hash, so the API shows
           what workers are doing.
  locks    one Redis lock per mission, so two workers never run the same mission at once.
"""
import json

from redis.asyncio import Redis

EVENTS = "atrium:events"
JOBS = "atrium:jobs"
STATES = "atrium:states"

redis: Redis | None = None


def enabled() -> bool:
    return redis is not None


async def connect(url: str | None = None, client: Redis | None = None) -> None:
    global redis
    redis = client or Redis.from_url(url, decode_responses=True)
    await redis.ping()


async def close() -> None:
    global redis
    if redis is not None:
        await redis.aclose()
    redis = None


async def publish(user_id: str, event: dict) -> None:
    await redis.publish(EVENTS, json.dumps({"user_id": user_id, "event": event}))


async def listen(deliver) -> None:
    """Forward every published event to deliver(user_id, event). Runs for the life of a web process."""
    pubsub = redis.pubsub()
    await pubsub.subscribe(EVENTS)
    try:
        async for message in pubsub.listen():
            if message.get("type") == "message":
                data = json.loads(message["data"])
                deliver(data["user_id"], data["event"])
    finally:
        await pubsub.aclose()


async def enqueue(job: dict) -> None:
    await redis.lpush(JOBS, json.dumps(job))


async def next_job(timeout: float = 5) -> dict | None:
    item = await redis.brpop(JOBS, timeout=timeout)
    return json.loads(item[1]) if item else None


async def set_state(agent_id: str, state: dict) -> None:
    await redis.hset(STATES, agent_id, json.dumps(state))


async def get_states(agent_ids: list[str]) -> dict[str, dict]:
    if not agent_ids:
        return {}
    values = await redis.hmget(STATES, agent_ids)
    return {a: json.loads(v) for a, v in zip(agent_ids, values) if v}


def mission_lock(mission_id: str):
    """Held while a mission graph runs. Expires after an hour in case a worker dies holding it."""
    return redis.lock(f"atrium:lock:mission:{mission_id}", timeout=3600)
