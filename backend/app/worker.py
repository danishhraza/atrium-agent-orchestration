"""The worker process: runs missions taken from the Redis job queue.

  cd backend && uv run python -m app.worker

Only used with ATRIUM_REDIS_URL. Run one or more next to the web process. Each worker resumes
unfinished missions on start (missions are checkpointed, so it does not matter which worker ran them
before) and then takes jobs as they arrive, a few at a time (ATRIUM_WORKER_CONCURRENCY).
"""
import asyncio
import signal

from . import bus, engine, ops, telemetry
from .config import settings
from .db import init_db
from .runtime import runtime


async def serve(stop: asyncio.Event) -> None:
    slots = asyncio.Semaphore(settings.worker_concurrency)
    while not stop.is_set():
        await slots.acquire()
        job = await bus.next_job(timeout=2)
        if job is None:
            slots.release()
            continue
        runtime.run_job(job).add_done_callback(lambda _: slots.release())


async def main() -> None:
    if not settings.redis_url:
        raise SystemExit("ATRIUM_REDIS_URL is not set: without Redis the web process runs missions itself.")
    ops.init_sentry("worker")
    init_db()
    await bus.connect(settings.redis_url)
    runtime.role = "worker"
    runtime.loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            asyncio.get_running_loop().add_signal_handler(sig, stop.set)
        except NotImplementedError:  # Windows: Ctrl+C still stops the process
            pass
    async with engine.open_checkpointer():
        print(f"Worker ready. Resuming {runtime.resume_unfinished()} unfinished mission(s).", flush=True)
        try:
            await serve(stop)
        finally:
            await runtime.idle_or_cancel(timeout=30)
    await bus.close()
    telemetry.flush()


if __name__ == "__main__":
    asyncio.run(main())
