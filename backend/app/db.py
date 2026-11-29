"""Data model. Every row is scoped to a user_id so the platform is multi-tenant by construction.

A user owns several rooms. Each room is a separate team: its own orchestrator, agents, chat and tasks.
Knowledge boxes, the API key and the learned router belong to the user, so they are shared across rooms.

Schema changes go through Alembic (backend/migrations); see init_db().
"""
import os
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from sqlalchemy import JSON, Boolean, Column, Integer, LargeBinary, false
from sqlalchemy.exc import IntegrityError
from sqlmodel import Field, Session, SQLModel, create_engine, select

from .config import settings


def new_id() -> str:
    return uuid.uuid4().hex[:12]


_last_now = datetime.min.replace(tzinfo=timezone.utc)
_now_lock = threading.Lock()


def now() -> datetime:
    """The current time, strictly increasing within this process. The system clock can return the same
    value twice (coarse on some platforms), and rows are ordered by these timestamps, so a message written
    a moment after another must never sort before it."""
    global _last_now
    with _now_lock:
        t = datetime.now(timezone.utc)
        if t <= _last_now:
            t = _last_now + timedelta(microseconds=1)
        _last_now = t
        return t


class User(SQLModel, table=True):
    id: str = Field(primary_key=True)  # the Clerk user id
    openrouter_key: str = ""           # encrypted at rest (security.encrypt); never sent to the client
    key_hint: str = ""                 # last 4 characters, for display
    tier_fast: str | None = None       # per-user model overrides; None = server default
    tier_balanced: str | None = None
    tier_smart: str | None = None
    judge_enabled: bool = True         # score finished tasks with an LLM judge (spends the user's tokens)
    router_mode: str = "heuristic"     # heuristic | learned
    explore_rate: float = 0.1          # share of auto-routed tasks sent to a random tier, to gather training data


class Room(SQLModel, table=True):
    """A separate team and workspace: its own orchestrator, agents, conversation and tasks."""
    id: str = Field(default_factory=new_id, primary_key=True)
    user_id: str = Field(index=True)
    name: str
    created_at: datetime = Field(default_factory=now)


class Agent(SQLModel, table=True):
    id: str = Field(default_factory=new_id, primary_key=True)
    user_id: str = Field(index=True)
    room_id: str = Field(index=True)
    name: str
    role: str = ""                 # one line: what this agent is for (used for routing)
    instructions: str = ""         # free-form system prompt written by the user
    tier: str = "auto"             # fast | balanced | smart | auto (difficulty-routed)
    model: str | None = None       # explicit OpenRouter model id, overrides tier
    tools: list[str] = Field(default_factory=list, sa_column=Column(JSON))
    parent_id: str | None = None   # "reports to" - None means reports to the orchestrator
    is_orchestrator: bool = False
    created_at: datetime = Field(default_factory=now)


class Box(SQLModel, table=True):
    """A knowledge box: an isolated document store. Agents only see boxes they are assigned."""
    id: str = Field(default_factory=new_id, primary_key=True)
    user_id: str = Field(index=True)
    name: str
    description: str = ""


class AgentBox(SQLModel, table=True):
    agent_id: str = Field(primary_key=True)
    box_id: str = Field(primary_key=True)


class McpServer(SQLModel, table=True):
    """An MCP tool server the user added. Agents use its tools only if granted it (AgentMcp)."""
    id: str = Field(default_factory=new_id, primary_key=True)
    user_id: str = Field(index=True)
    name: str
    url: str
    headers: str = ""               # encrypted JSON of auth headers (security.encrypt); never sent to the client
    header_names: list[str] = Field(default_factory=list, sa_column=Column(JSON, nullable=False, server_default="[]"))
    catalog_id: str | None = None   # set when added from the shelf
    # OAuth sign-in (servers like Notion's): "" for key/no auth, else connected | needs_sign_in.
    oauth_status: str = ""
    oauth_tokens: str = ""          # encrypted JSON of the access/refresh tokens
    oauth_client: str = ""          # encrypted JSON of the dynamically registered OAuth client
    # Pause the mission and ask the user before any of this server's tools runs (see engine.call_tools).
    require_approval: bool = Field(default=True, sa_column=Column(Boolean, nullable=False, server_default=false()))
    created_at: datetime = Field(default_factory=now)


class Approval(SQLModel, table=True):
    """A tool call waiting for the user's yes or no. The id is LangGraph's interrupt id, which is what
    resuming the paused mission needs."""
    id: str = Field(primary_key=True)
    user_id: str = Field(index=True)
    room_id: str = Field(index=True)
    mission_id: str
    task_id: str | None = None
    agent_id: str
    tool: str
    args: dict = Field(default_factory=dict, sa_column=Column(JSON))
    status: str = "pending"         # pending | approved | rejected
    note: str = ""                  # optional reason from the user, passed to the agent
    created_at: datetime = Field(default_factory=now)


class AgentMcp(SQLModel, table=True):
    agent_id: str = Field(primary_key=True)
    server_id: str = Field(primary_key=True)


class Document(SQLModel, table=True):
    id: str = Field(default_factory=new_id, primary_key=True)
    user_id: str = Field(index=True)
    box_id: str = Field(index=True)
    filename: str
    n_chunks: int = 0
    created_at: datetime = Field(default_factory=now)


class Chunk(SQLModel, table=True):
    id: str = Field(default_factory=new_id, primary_key=True)
    box_id: str = Field(index=True)
    document_id: str = Field(index=True)
    text: str
    embedding: bytes = Field(sa_column=Column(LargeBinary))


class Task(SQLModel, table=True):
    """A unit of work. A task with no parent assigned to the orchestrator is a 'mission'."""
    id: str = Field(default_factory=new_id, primary_key=True)
    user_id: str = Field(index=True)
    room_id: str = Field(index=True)
    title: str
    brief: str = ""
    status: str = "pending"        # pending | in_progress | waiting | done | failed | paused (a mission stopped by a failure)
    assignee_id: str
    created_by: str = "user"       # agent id or "user"
    parent_id: str | None = Field(default=None, index=True)
    # Sibling tasks that must finish first; their results are handed to this task's agent.
    depends_on: list[str] = Field(default_factory=list, sa_column=Column(JSON, nullable=False, server_default="[]"))
    result: str = ""
    handoffs: int = 0
    rounds: int = Field(default=0, sa_column=Column(Integer, nullable=False, server_default="0"))  # extra delegation rounds its owner ran
    trace_id: str | None = None
    created_at: datetime = Field(default_factory=now)
    updated_at: datetime = Field(default_factory=now)


class Message(SQLModel, table=True):
    """Everything anyone said to anyone. sender/recipient are agent ids or "user"."""
    id: str = Field(default_factory=new_id, primary_key=True)
    user_id: str = Field(index=True)
    room_id: str = Field(index=True)
    sender: str
    recipient: str
    kind: str                      # chat | delegate | handoff | consult | reply | result | report
    content: str
    task_id: str | None = None
    trace_id: str | None = None
    created_at: datetime = Field(default_factory=now)


class RunLog(SQLModel, table=True):
    """One row per agent run: what it cost and (once judged) how good it was.

    This is the local mirror of a Langfuse trace, and the training set for the learned router.
    """
    id: str = Field(default_factory=new_id, primary_key=True)
    user_id: str = Field(index=True)
    agent_id: str
    task_id: str | None = None
    trace_id: str | None = None
    mode: str                      # chat | task | synthesize
    tier: str                      # fast | balanced | smart | custom
    routed_by: str                 # fixed | heuristic | learned | explore
    model: str
    text: str                      # the request, truncated: the router's input feature
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0              # USD, as reported by OpenRouter
    latency: float = 0.0           # seconds
    score: float | None = None     # judge score 0..1, filled in asynchronously
    created_at: datetime = Field(default_factory=now)


class RouterModel(SQLModel, table=True):
    """The trained difficulty router for one user (see router.py)."""
    user_id: str = Field(primary_key=True)
    weights: dict = Field(default_factory=dict, sa_column=Column(JSON))
    n_samples: int = 0
    trained_at: datetime = Field(default_factory=now)


os.makedirs(settings.data_dir, exist_ok=True)
_sqlite = settings.db_url.startswith("sqlite")
engine = create_engine(
    settings.db_url,
    # No "is it alive?" ping on every checkout: that is a full round trip each time, which adds up fast
    # against a distant database. Connections are replaced after five minutes instead, before idle-timeouts.
    pool_pre_ping=False, pool_recycle=300,
    # prepare_threshold=None: no server-side prepared statements, so pooled Postgres connections
    # (Supabase/Neon poolers) work too.
    connect_args={"check_same_thread": False} if _sqlite else {"prepare_threshold": None},
    # Room for the page's parallel reads (11) with spare: connections beyond pool_size are opened and closed
    # on every use, and opening one costs a TLS handshake, several round trips.
    **({} if _sqlite else {"pool_size": 20, "max_overflow": 10}),
)
# Reads run without a transaction: no BEGIN / ROLLBACK round trips around a single SELECT.
_read_engine = engine.execution_options(isolation_level="AUTOCOMMIT")


BASELINE = "0001"  # the schema as it was before migrations existed (created by SQLModel.create_all)


def init_db() -> None:
    """Bring the database schema up to date by running Alembic migrations.

    A database created before migrations existed already has the baseline tables but no
    alembic_version table; it is stamped at the baseline first so only newer migrations run.
    """
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import inspect

    cfg = Config(os.path.join(os.path.dirname(__file__), "..", "alembic.ini"))
    cfg.set_main_option("script_location", os.path.join(os.path.dirname(__file__), "..", "migrations"))
    with engine.begin() as conn:
        cfg.attributes["connection"] = conn
        tables = set(inspect(conn).get_table_names())
        if "alembic_version" not in tables and "agent" in tables:
            command.stamp(cfg, BASELINE)
        command.upgrade(cfg, "head")


def session() -> Session:
    return Session(engine, expire_on_commit=False)


def reader() -> Session:
    """A session without a transaction (autocommit): for reads, and for a write that is one statement.
    It saves the BEGIN and COMMIT round trips a transaction costs."""
    return Session(_read_engine, expire_on_commit=False)


quick = reader  # the name used where a single write happens


@contextmanager
def writer():
    """A transaction for a change made of several statements, committed when the block ends.

    On Postgres the statements are pipelined: queued and sent together, so the whole change costs
    about one round trip instead of one per statement (plus BEGIN and COMMIT). Inside it use direct
    insert / update / delete statements and new objects; avoid loading an object and then changing
    it, because the ORM checks such updates row by row, which pipelining delays."""
    with session() as s:
        if _sqlite:
            yield s
            s.commit()
            return
        with s.connection().connection.driver_connection.pipeline():
            yield s
            s.commit()


_known_users: dict[str, Room] = {}  # users whose account and first room exist, so we skip re-checking


def forget_user(user_id: str) -> None:
    """Call when a user's rooms change in a way that may remove their first room."""
    _known_users.pop(user_id, None)


def ensure_user(user_id: str) -> Room:
    """Create the user and their first room on first sight. Returns their oldest room.
    Runs on every request, so it is answered from memory once the user is known."""
    if user_id in _known_users:
        return _known_users[user_id]
    room = _ensure_user(user_id)
    _known_users[user_id] = room
    return room


def _ensure_user(user_id: str) -> Room:
    with session() as s:
        if not s.get(User, user_id):
            s.add(User(id=user_id))
            try:
                s.commit()
            except IntegrityError:  # two first requests raced; the other one created the row
                s.rollback()
        room = s.exec(select(Room).where(Room.user_id == user_id).order_by(Room.created_at)).first()
    return room or create_room(user_id, "Main room")


def create_room(user_id: str, name: str) -> Room:
    """A room always starts with its own orchestrator."""
    room = Room(user_id=user_id, name=name)
    with writer() as s:
        s.add(room)
        s.add(Agent(user_id=user_id, room_id=room.id, name=settings.orchestrator_name, is_orchestrator=True,
                    tier="balanced", role="Orchestrator: routes requests to the right agent and reports back"))
    return room


def orchestrator(room_id: str) -> Agent:
    with session() as s:
        return s.exec(select(Agent).where(Agent.room_id == room_id, Agent.is_orchestrator)).one()
