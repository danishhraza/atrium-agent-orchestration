# Atrium: architecture and plan

Atrium is a platform where a user builds their own team of AI agents, gives each one a role, tools,
a model tier and access to specific document stores, and then talks to a single orchestrator
("Jarvis") that routes work, tracks it, and reports back. A live clubhouse view shows who is asleep,
thinking, using a tool, or walking over to talk to whom. Users sign in with Clerk and bring their
own OpenRouter key.

## The shape of it

```
                        ┌──────────────── React UI ────────────────┐
                        │ live floor · chat · tasks · comms · boxes │
                        └───────▲──────────────────────┬───────────┘
                         events │ WebSocket       REST │
┌───────────────────────────────┴──────────────────────▼──────────────────────────────┐
│ FastAPI                                                                              │
│  ┌──────────── LangGraph engine ───────────────┐   ┌────────── Knowledge ─────────┐  │
│  │ agent graph:   model ⇄ tools                │   │ boxes · documents · chunks   │  │
│  │ mission graph: dispatch → run_task ∥ … →    │──▶│ search filtered by AgentBox  │  │
│  │                synthesize   (checkpointed)  │   └──────────────────────────────┘  │
│  └──────┬──────────────────────┬───────────────┘                                     │
│         │ every model call     │ every graph step / tool / retrieval                 │
│  ┌──────▼──────┐        ┌──────▼──────┐        ┌────────────────────────────────┐    │
│  │ ChatOpenAI  │        │  Langfuse   │        │ SQLite or Postgres: app tables │    │
│  │ tier router │        │ traces+evals│        │ + LangGraph checkpoints        │    │
│  └──────┬──────┘        └─────────────┘        └────────────────────────────────┘    │
└─────────┼────────────────────────────────────────────────────────────────────────────┘
          ▼
  OpenRouter, with the calling user's own key (any model, per tier)
```

## Decisions, and why

**Hierarchy: a tree with the orchestrator at the root, parents optional.**
**Rooms.** A user has any number of rooms ("Sales team", "Research desk"). Each room is a separate
team with its own orchestrator, agents, conversation and tasks; agents can only see, delegate to or
message teammates in their own room. Knowledge boxes, the API key and the learned router belong to
the account, so one box can be granted to agents in several rooms.

Every room gets one orchestrator. Agents report to it by default; an agent can instead report to
another agent, which makes that agent a *lead*. Delegation follows the tree (the orchestrator can
delegate to anyone, a lead only to its direct reports), and results flow back up the same path: when
all of a parent's subtasks finish, the parent is re-run to synthesize them. The same two mechanisms
(fan-out, fan-in) work at every level, so "4 sales reps under a sales lead under Jarvis" needs no
special code. Flat teams are just a tree of depth one, so the parent is there when needed and
invisible when not.

**Three ways agents interact, each with a different ownership rule.**

| Primitive | Who owns the work afterwards | Used for |
|---|---|---|
| `delegate_task` | the delegator still owns the outcome; the assignee owns a subtask | splitting work downward |
| `handoff_task` | the receiver owns it fully; the sender is done | "this isn't mine, it's theirs" |
| `message_agent` | nobody changes; it's a question and an answer | borrowing a peer's knowledge |

Handoffs are capped per task and consults are depth-limited, so agents can't ping-pong forever.

**Collaboration tools are granted by position, not configured.** The user ticks optional tools
(calculator, web fetch, clock). `search_knowledge` appears when the agent has a box. Delegation tools
appear when the agent has reports. Users can't build a team that is wired wrong.

**Selective RAG is enforced in the query, not the prompt.** `AgentBox` is a join table; retrieval
does `WHERE box_id IN (boxes assigned to this agent)`. An agent that is told (or tricked by a
document) to "search the other team's list" simply has no rows to find. This is covered by a
deterministic test and an eval gate (`box_leak` must be 0).

**Model per agent, or by difficulty.** Each agent picks `fast`, `balanced`, `smart`, an explicit
OpenRouter model id, or `auto`. Each user maps the three tiers to models of their choice. The client is
LangChain's `ChatOpenAI` pointed at OpenRouter's OpenAI-compatible API: OpenRouter is already the
multi-provider gateway, so no second abstraction layer is needed.

**The learned router.** For `auto` agents the question is "what is the cheapest tier that will do
this well enough?".
- Every agent run is logged with its cost (`RunLog`), and every finished task is scored 0 to 1 by an
  LLM judge. Those rows are the training set.
- Per tier, a small logistic regression predicts "will this tier pass the judge on this request?"
  from hashed words plus a few shape features (length, hard-task keywords, digits, questions).
- Routing picks the cheapest tier whose predicted pass probability is at least 0.75, else the top tier.
- A configurable share of auto tasks (10% by default) goes to a random tier. Without that
  exploration the system would never learn that a cheap model is good enough for something the
  heuristic always sends upmarket.
- Until a user has 15 judged runs on the fast and balanced tiers, routing falls back to keyword and
  length rules.
- `evals/router_bench.py` produces the cost and quality comparison: it runs a task set on all three
  tiers, then replays each policy against that matrix, scoring the learned router with 5-fold
  cross-validation so it is never graded on tasks it trained on.

**Bring your own key, behind real auth.** Clerk issues the session; the backend verifies the JWT
against the Clerk instance's public keys (derived from the publishable key, so the server holds no
Clerk secret). Each user's OpenRouter key is validated with OpenRouter, encrypted with Fernet under
a server secret, and never returned to the browser; only the last four characters are shown.

**Asynchronous by default.** A chat message returns one reply immediately. Delegated work continues
in background asyncio tasks and the final report arrives over the WebSocket. That is what lets you
ask Jarvis "what's everyone doing?" while a mission is still running.

**Mechanics and quality are tested separately.** The test-suite swaps the model call for a scripted
stand-in, so delegation, handoff, isolation, auth and routing logic are checked deterministically and
for free. The application itself has no mock mode; model quality is answered by the evals.

## Data model

`User` (settings, encrypted key) 1—* `Agent` (self-referencing `parent_id`) · `Agent` *—* `Box` via `AgentBox` ·
`Box` 1—* `Document` 1—* `Chunk(embedding)` · `Task` (self-referencing `parent_id`; a root task is a
mission) · `Message(sender, recipient, kind)` is the full communication log · `RunLog` (cost, tier, judge score per run) ·
`RouterModel` (trained weights per user). Every table carries
`user_id`; every query filters on it.

## Storage

One relational database holds everything, including the vectors. Locally that is a SQLite file
(`backend/data/atrium.db`); in production it is whatever Postgres `ATRIUM_DATABASE_URL` points at
(for Supabase or Neon, use the Postgres **connection string**, not an API or anon key).

**Schema changes go through Alembic** (`backend/migrations/`). The app runs `alembic upgrade head` on
startup, so a deploy migrates itself. A database created before migrations existed is stamped at
the baseline (`0001`) first, then upgraded; migration `0002` added rooms and moved each user's existing
agents, tasks and messages into a "Main room", so no data is lost. After changing a model in
`app/db.py`, run `uv run alembic revision --autogenerate -m "..."` from `backend/` and review the file:
autogenerate does not know how to backfill existing rows (see `0002_rooms.py` for the pattern).

| Table | One row per | Key columns | Scoped by |
|---|---|---|---|
| `room` | team workspace | name | `user_id` |
| `user` | signed-in person (id = Clerk user id) | encrypted OpenRouter key, key hint, tier models, judge on/off, router mode, explore rate | is the scope |
| `agent` | agent | name, role, instructions, tier, model override, tools, `parent_id` (reports to), `is_orchestrator` | `user_id`, `room_id` |
| `box` | knowledge box | name, description | `user_id` |
| `agentbox` | agent-to-box grant | `agent_id`, `box_id` | via agent and box |
| `mcpserver` | MCP tool server the user added | name, URL, encrypted auth headers, header names, shelf id, ask-first switch, OAuth status and encrypted tokens | `user_id` |
| `agentmcp` | agent-to-server grant | `agent_id`, `server_id` | via agent and server |
| `approval` | tool call waiting for a yes or no | interrupt id, mission, task, agent, tool, arguments, status, note | `user_id`, `room_id` |
| `document` | uploaded file | filename, chunk count, `box_id` | `user_id` |
| `chunk` | passage of a document | text, `embedding` (float32 bytes), `box_id`, `document_id` | via box |
| `task` | unit of work | title, brief, status, assignee, creator, `parent_id`, result, handoffs, trace id | `user_id`, `room_id` |
| `message` | anything anyone said | sender, recipient, kind, content, task id, trace id | `user_id`, `room_id` |
| `runlog` | agent run | tier, routed_by, model, tokens, cost, latency, judge score, request text | `user_id` |
| `routermodel` | trained router | weights, sample count, trained at | `user_id` (primary key) |

**Everything is stored per user.** Every route resolves the caller from their Clerk session, and
every query filters on that user id, so one account can never read or change another's agents,
boxes, tasks or messages (covered by a test).

**There is no separate vector database: vectors live in the same Postgres.** Every chunk keeps its
embedding as bytes (portable, works on SQLite). On Postgres with the pgvector extension (Supabase and
Neon have it), migration 0005 also stores it in an indexed `vector(1536)` column (`embedding_vec`, HNSW
index, cosine distance), and search asks Postgres for the nearest chunks instead of reading every chunk
into Python. The box filter is part of the same query, so access control is unchanged. Chunks without
an indexed vector (an embedding of another size) are still searched the portable way, alongside. If
pgvector cannot be enabled, the migration skips it and everything keeps working the portable way.

**Uploaded originals** are kept by `app/storage.py`: on local disk by default, or in a private Supabase
Storage bucket (`ATRIUM_STORAGE=supabase` plus the project URL and service key). Search never reads
them; they exist so a box can be re-indexed later. Use Supabase Storage on hosts whose disk is wiped
on each deploy. Deleting a box deletes its originals.

**Configuration is read once at startup.** After editing `backend/.env`, stop and start the server;
`--reload` only watches code. Changing the database URL starts with empty tables, and switching from
dev auth to Clerk gives you a new user id, so earlier local data will not appear under the new login.

## The engine (LangGraph)

Execution is two LangGraph graphs, in [backend/app/engine.py](../backend/app/engine.py).

**The agent graph** is one agent working: `model → tools → model …` until the model answers without
asking for a tool, hands its task off, or reaches `ATRIUM_MAX_STEPS`. Its state is the message list,
the step count, the subtasks it delegated and the tokens and dollars it spent. The tools node is our
own rather than LangGraph's prebuilt `ToolNode`, because each agent's tool set depends on its room,
its reports and its knowledge boxes.

**The mission graph** runs a delegated request as a scheduler over the task tree:

```
START → dispatch ──Send──▶ run_task (task A) ─┐
           ▲     ├─Send──▶ run_task (task B) ─┤   all pending tasks run in parallel
           │     └─Send──▶ synthesize (task C)┤   a task whose subtasks are finished is summarised
           └──────────────────────────────────┘   repeat until the root task is done
```

`run_task` runs one agent on one task through the agent graph. The agent finishes (task `done`), hands
off (task back to `pending` with a new owner), or, if it is a lead, delegates further (its subtasks
become `pending` and it `waiting`s for them). All branches flow back into `dispatch`, the join point,
so routing always sees every branch's result: the standard LangGraph map-reduce shape.

**Checkpointing.** The mission graph is compiled with a checkpointer and runs on
`thread_id = mission id`. The agent graph runs as a subgraph inside `run_task` and inherits the
checkpointer, so state is saved after every model call and every tool call of every agent. The
checkpointer is Postgres in production (same database as the app; LangGraph creates its own
`checkpoint*` tables, outside our Alembic schema), SQLite locally, and in-memory in tests. On Windows
the Postgres saver runs its queries in worker threads, because psycopg's async mode cannot run on the
event loop uvicorn uses there.

**Streaming.** The model step streams its reply (`astream`): each piece of text is pushed to the
browser as a `delta` event while it is written, and the pieces are summed back into one complete
message, with tool calls and token usage, for the graph state. The chat shows the reply growing, and
the agent's speech bubble in the room shows its newest words.

**The task table** is still where the UI reads tasks from: nodes write each task's status and result
as they go. The graph's state is what drives execution; the rows are its readable mirror.

**Replanning.** When an owner (the orchestrator or a lead) writes its summary, it may start another
round of work instead, if the results show the request needs it: a finding that needs another agent's
skill, a gap, a draft that needs another pass. Its summary step then has `delegate_task` (with
`wait_for`), the new tasks join the same mission, and it summarises again once they finish. Rounds are
capped (`ATRIUM_MAX_ROUNDS`, default 2), so an owner cannot keep the mission going forever, and every
round is ordinary checkpointed tasks, visible in the Tasks tab and on the floor.

**Chat context.** Each message to an agent is sent with your last 12 messages with that agent, so it
can follow the conversation. **New conversation** (in the chat header) drops a marker: only messages
after it are sent from then on. Earlier messages stay visible, dimmed, below a divider.

**Database round trips.** A round trip to a hosted database costs as much as the distance to it
(about 300 ms from another continent, about 1 ms when the app runs in the same region). So the app
keeps them few: reads run without a transaction, connections are not pinged on every use, a known
user is not re-checked on every request, and the page's 11 reads run in parallel. A page refresh costs
about two round trips. Writes that need several statements (`db.writer()`) are sent in one psycopg
pipeline, so a whole delete or agent save costs about one round trip plus the commit. Single-row
writes (`db.quick()`) run in autocommit, with no BEGIN or COMMIT.

The UI does not wait for any of this. Creating, renaming or deleting a room, box or agent changes the
screen at once (`act()` in `App.tsx`), sends the request, and then reloads the room from the server;
if the request fails the error is shown and the reload puts the true state back. Each room the user
has viewed is cached, so switching back to it is instant and is refreshed in the background.
Deploy the app in the same region as the database.

## Request lifecycle

1. `POST /api/chat` → `Runtime.chat(orchestrator, text)` runs the orchestrator through the agent graph.
2. It answers, or calls `delegate_task` one or more times. The first delegation opens a mission task;
   each delegation creates a subtask.
3. The reply returns to the user, and a mission graph starts in the background for the subtasks.
4. Each assignee works its task. It may search its boxes, consult a peer, hand off, or delegate further.
   Each agent works one task at a time; different agents work in parallel.
5. When the last subtask of a parent finishes, the mission graph runs `synthesize` for the parent.
6. The root result is sent to the user as the final report. Each finished task is scored by an LLM judge.

Agent replies are rendered as Markdown in the chat (headings, lists, tables, links, images), and the
agent prompt tells agents so: a shopping agent can return a comparison table with product links.
Raw HTML in model output is never rendered.

Every step emits `state`, `message` and `task` events over the WebSocket; the floor view is a pure
function of those events: an agent in the `talking` state walks to its peer's desk.

**Seeing the mission.** The orchestrator sits at the back and everyone else stands on an arc in front,
in reporting order and evenly spaced (alternating rows past five agents), so any line between two
agents crosses open floor. The newest mission is drawn on the floor: an arrow from whoever assigned
each task to its agent, coloured by the task's status, and an orange arrow for every hand-over. A
hand-over is when a task that waited (`wait_for`) starts: the result it waited for is posted as a
`handover` message from that agent to this one, so research → writing shows as a triangle: the
orchestrator assigns both, the researcher hands its result to the writer, and both report back.

## Tools from MCP servers

Agents can use tools from any Model Context Protocol server, with the same access model as knowledge
boxes: you add servers to your account, then grant each agent the ones it may use. Code:
[backend/app/mcp.py](../backend/app/mcp.py).

- **Adding a server.** From the shelf (servers checked to work with no setup: Parallel and Exa web
  search today), or any URL with an optional auth header. The server is connected to before it is
  saved, so a broken URL or key is rejected straight away. Header values are encrypted like the
  OpenRouter key and never sent back to the browser; only their names are shown.
- **Browsing the MCP Registry.** Settings can search the official MCP Registry. Only hosted, active,
  streamable-HTTP servers (latest version) are shown, with the auth headers they need; picking one fills
  in the add-server form. Listings are unvetted community entries, and the UI says so.
- **Only public https servers.** Agents act on untrusted text, so a server URL may not point at a
  private or local address. Running local (stdio) MCP programs is not offered: on a shared server that
  would mean running arbitrary code.
- **At run time** each granted server's tools are loaded with `langchain-mcp-adapters` as LangChain
  tools (cached a few minutes), renamed `<server>__<tool>` so two servers can both have a `search`,
  and wrapped into the same `Tool` shape as the built-in tools. The agent graph treats them alike.
- **A server that is down never stops the agent.** Its tools are left out of that run and the agent's
  prompt says so, so it can tell the user instead of guessing.
- **Results** arrive as MCP content blocks; their text is passed to the model, truncated past 12,000
  characters.

**Servers that need a sign-in (OAuth).** Some servers, like Notion's official one, use OAuth instead
of a key. Adding one whose anonymous request gets an OAuth challenge saves it as "needs sign-in";
**Sign in** then opens the provider's login in a new window. The protocol (discovery from the 401
challenge, dynamic client registration, PKCE, token refresh) is the official MCP SDK's
`OAuthClientProvider`; `app/mcp_oauth.py` gives it encrypted token storage on the server's row, hands
its sign-in URL to the browser, and waits for `/api/mcp/oauth/callback`. Agents' runs reuse the stored
tokens; if they can no longer be refreshed, the server goes back to "needs sign-in" and its tools are
skipped. The provider must be able to redirect back to the app, so `ATRIUM_PUBLIC_URL` must be the
address users reach the app at.

**Approvals.** Each server has an "ask first" switch (on by default for servers added by URL, off for
the read-only search servers on the shelf). When an agent in a mission calls such a tool, the tools step
calls LangGraph's `interrupt()`: the mission pauses at its checkpoint, the request is stored in the
`approval` table, and it appears at the top of the screen with the tool's arguments and Approve /
Reject. The answer resumes the mission with `Command(resume=...)`; a rejection (with an optional note)
goes back to the agent as the tool's result. Two details matter:
- A paused step restarts from its beginning when resumed, so the tools step asks for every approval
  it needs before running any tool. A tool that already ran is never run twice.
- Only checkpointed work can pause. In a direct chat with an agent, an approval-only tool is declined
  with an explanation, and the agent tells you to ask for it as a task.

## Processes: one, or web + workers

**One process (default).** The web process serves the API and runs missions in the background.
Simple, and enough for one server.

**Web + workers (`ATRIUM_REDIS_URL`).** Code: [backend/app/bus.py](../backend/app/bus.py),
[backend/app/worker.py](../backend/app/worker.py).
- The web process only queues mission work (start, resume, an approval answer) on a Redis list.
- Worker processes (`python -m app.worker`) take jobs and run the mission graphs. Missions are
  checkpointed in the database, so any worker can pick up any mission, and each worker resumes
  unfinished missions when it starts.
- Every live event is published on a Redis channel, and each web process forwards it to the browsers
  connected to it. Agent states live in a Redis hash, so the API shows what workers are doing.
- A Redis lock per mission stops two workers from running the same mission at once.
- Chat turns still run in the web process: they are a request and a reply.

What this buys: deploys and crashes don't stop work in progress, missions don't compete with API
requests for the web process, and both sides scale independently. Two limits remain: an agent's
"one task at a time" lock is per process, so with several workers an agent can work two tasks at once;
and an OAuth sign-in must come back to the web process that started it.

## Production

- **Deploy**: one Docker image runs the web process or a worker (`Dockerfile`, `render.yaml`).
- **Health**: `GET /api/health` checks the database (and Redis when configured).
- **Errors**: Sentry when `ATRIUM_SENTRY_DSN` is set, for the web process and workers, with no
  personal data attached.
- **Rate limits**: per user and per action (20 chat messages a minute by default, uploads, adding MCP
  servers, sign-ins, settings). Counted in Redis when configured, so every web process shares one count;
  otherwise in memory. Over the limit returns 429 with `Retry-After`.
- **CI**: GitHub Actions runs the tests, checks that migrations match the models, builds the UI and
  builds the Docker image on every push.

## Failure and resume

- **Transient errors retry automatically.** Network failures, timeouts, rate limits and provider
  outages are retried by the graph's `RetryPolicy` (3 attempts, backing off). Nobody has to press anything.
- **Other errors pause the mission.** A bad key, no credit or an unknown model needs the user to act.
  The failed task is marked `failed` with a readable reason, the mission is marked `paused`, and the
  orchestrator posts a report saying what stopped and that finished work is kept.
- **Retry continues from the checkpoint.** The Retry button, `POST /api/tasks/{id}/retry`, or telling the
  orchestrator "try again" (its `retry_failed` tool) all resume the paused graph. The failed agent
  continues **from the step it failed on**: earlier model calls and tool calls are not repeated.
  Parallel tasks that had finished keep their results and are not run again.
- **One honest caveat.** When a task fails, LangGraph cancels sibling tasks still in progress at that
  moment. They are not lost: on resume they continue from their own last finished step, so at most the
  one step each was on is repeated.
- **Restarts.** On startup the server resumes every mission that was running when it stopped, from its
  last checkpoint. Paused missions wait for the user.
- **Missions from before the engine** (no checkpoint) are rebuilt from the task rows on retry: finished
  tasks are kept and the rest run.

All of this is covered by tests: resume inside a task without redoing finished steps, finished parallel
tasks kept, automatic retry of transient errors, and resuming from an on-disk checkpoint after a
simulated restart.

## What is deliberately simple today, and the upgrade path

| Today | When it matters | Then |
|---|---|---|
| SQLite by default; Postgres via `ATRIUM_DATABASE_URL` | any deployment | set the URL (no Docker needed with a hosted Postgres) |
| Router trains on demand (button) | steady traffic | retrain on a schedule; pool anonymised data across users for cold start |

## Ideas that would make it more impressive

- **Council mode**: fan the same question out to several agents on different models, have them
  critique each other, and let the orchestrator synthesize. The fan-out/fan-in machinery already exists.
- **Per-agent memory**: a private, writable knowledge box each agent appends its own notes to.
