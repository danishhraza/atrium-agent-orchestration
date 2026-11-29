import os
import tempfile

# Must run before `app` is imported: isolated database, dev auth, offline embeddings, no tracing,
# and backend/.env is not read at all, so no real service (Langfuse, Sentry, Redis) is ever contacted.
os.environ["ATRIUM_SKIP_DOTENV"] = "1"
for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "ATRIUM_SENTRY_DSN", "ATRIUM_REDIS_URL", "ATRIUM_CLERK_PUBLISHABLE_KEY"):
    os.environ.pop(name, None)
os.environ["ATRIUM_DATA_DIR"] = tempfile.mkdtemp(prefix="atrium-test-")
os.environ["ATRIUM_DEV_AUTH"] = "1"
os.environ["ATRIUM_EMBEDDING_MODEL"] = "local"
os.environ["ATRIUM_DATABASE_URL"] = ""
os.environ.pop("LANGFUSE_PUBLIC_KEY", None)

import pytest  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from app import engine, llm  # noqa: E402
from app.db import init_db  # noqa: E402
from tests import fake_llm  # noqa: E402

init_db()


@pytest.fixture(autouse=True)
def scripted_llm(monkeypatch):
    """No test ever calls a real model or the network."""
    monkeypatch.setattr(llm, "chat_model", fake_llm.chat_model)

    async def no_prices():
        return {}

    monkeypatch.setattr(llm, "models", no_prices)
    fake_llm.FakeChat.calls = []


@pytest.fixture(autouse=True)
def checkpointer(monkeypatch):
    """Missions checkpoint to memory in tests (a test that needs a real file swaps in SQLite)."""
    monkeypatch.setattr(engine, "checkpointer", InMemorySaver())
    monkeypatch.setattr(engine, "RETRY_INTERVAL", 0.01)
    engine._mission_graphs.clear()
