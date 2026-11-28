# Atrium

Build your own team of AI agents. Give each one a role, tools, a model and its own documents, then
talk to one orchestrator ("Jarvis") that routes the work, tracks it and reports back, while you
watch the team work in a live clubhouse: agents nap at their desks, think, use tools, and walk over
to each other to talk.

- **Rooms**: run several separate teams, each with its own orchestrator, agents, chat and tasks.
- **Build any team**: 4 sales reps each with their own call list, a marketing pod, a research desk.
  Agents optionally report to a lead, who can delegate further.
- **One point of contact**: ask Jarvis for anything, including "what's everyone working on?" and
  "what did Eli tell Wren?". Or message any agent directly for a single reply.
- **Real teamwork**: agents delegate, hand off tasks, and consult each other. A task can wait for others
  and receive their results (research, then writing). The room draws who assigned what to whom and
  every hand-over between agents. Every exchange is logged.
- **Tools from any MCP server**: give agents web search (free, from the built-in shelf) or any MCP server
  by URL. Like knowledge boxes, each agent only gets the servers you grant it.
- **Selective RAG**: upload files into knowledge boxes; an agent can only search boxes it is assigned.
- **Bring your own key**: each user signs in (Clerk) and adds their own OpenRouter key, stored
  encrypted. Any tool-capable OpenRouter model can back any tier.
- **Learned model routing**: "auto" agents get the cheapest model tier predicted to pass, from a
  router trained on the user's own judged runs. A benchmark reports cost and quality against always
  using the top model.
- **Durable missions (LangGraph)**: every step of every agent is checkpointed. Transient errors retry
  on their own; anything else pauses the mission, and Retry continues from the exact step that failed.
  Missions interrupted by a restart carry on when the server comes back.
- **Readable answers**: agent replies render as Markdown, so lists, comparison tables, links and
  images show properly in the chat.
- **Observable and evaluated**: every run traced in Langfuse and costed locally; LLM-judge scores on
  live traffic; an offline eval suite with CI gates.

## Run it locally

Needs Python 3.11+ with [uv](https://docs.astral.sh/uv/) and Node 20+. No Docker.

```bash
cd backend && uv sync
```
```bash
cd frontend && npm install && npm run build
```

Create `backend/.env` (see `backend/.env.example`). The quickest local setup skips login:

```
ATRIUM_DEV_AUTH=1
```

```bash
cd backend && uv run uvicorn app.main:app --port 8000
```

Open http://localhost:8000, click **Settings**, paste an OpenRouter key, then **Load demo team**.

Settings in `backend/.env` are read at startup: restart the server after changing them.

For frontend development, run `npm run dev` in `frontend/` (port 5173, proxies to the backend).

## Ship it

One Docker image (`Dockerfile`) serves the API and the built UI, and also runs as a worker. It deploys
to any container host; `render.yaml` is a ready Render Blueprint (New > Blueprint, pick this repo).

1. **Auth**: a Clerk production instance for your domain; set `ATRIUM_CLERK_PUBLISHABLE_KEY`. Never set
   `ATRIUM_DEV_AUTH` on a server.
2. **Secret**: `ATRIUM_SECRET_KEY` (command in `.env.example`). It encrypts users' API keys and MCP
   credentials; keep it stable.
3. **Database**: `ATRIUM_DATABASE_URL`, a Postgres connection string. On Supabase use the **Session
   pooler** string (IPv4; the direct `db.<project>.supabase.co` host is IPv6-only, which many hosts
   cannot reach). The app migrates the schema on start, including pgvector.
4. **Files**: `ATRIUM_STORAGE=supabase` plus the project URL and service key, with a private bucket,
   so uploads survive deploys.
5. **Public URL**: `ATRIUM_PUBLIC_URL`, the address users reach the app at (OAuth sign-ins return there).
6. **Optional**: `ATRIUM_REDIS_URL` (for example Upstash) to run missions in a separate worker service;
   `ATRIUM_SENTRY_DSN` for error tracking; Langfuse keys for tracing.

The host's health check is `GET /api/health`. Every push runs CI (tests, a migrations-match-models
check, the UI build, and the Docker build).

## Check it

```bash
cd backend && uv run pytest
```

These call real models and need `OPENROUTER_API_KEY` in the environment:

```bash
cd backend && uv run python -m evals.run
```
```bash
cd backend && uv run python -m evals.router_bench --limit 12
```

## Read more

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): design decisions, tables and storage, lifecycle, roadmap
- [docs/LANGFUSE_GUIDE.md](docs/LANGFUSE_GUIDE.md): tracing model, the optimisation loop, evals, the router

## Layout

```
backend/app/db.py          tables (rooms, agents, tasks, ...) and startup migration
backend/migrations/        Alembic schema migrations
backend/app/engine.py      LangGraph: agent graph, mission graph, checkpointer
backend/app/runtime.py     entry points into the graphs, live events, task rows, judging
backend/app/router.py      heuristic and learned difficulty routers
backend/app/tools.py       tool registry: optional, knowledge, collaboration
backend/app/rag.py         knowledge boxes and access-filtered retrieval
backend/app/mcp.py         MCP tool servers: shelf, connection, per-agent access
backend/app/llm.py         OpenRouter via LangChain ChatOpenAI, per-user credentials, cost
backend/app/security.py    Clerk token verification, API-key encryption
backend/app/telemetry.py   Langfuse wrapper
backend/evals/             eval suites, router benchmark
frontend/src/Room.tsx      the clubhouse
frontend/src/Markdown.tsx  safe Markdown rendering of agent replies
```

## Known limits

- **Live services checked by hand, not by tests.** Real OpenRouter calls, Clerk, Supabase (Postgres,
  pgvector) and the MCP shelf have been exercised for real. Supabase Storage, Redis, Sentry, an OAuth
  sign-in with a real provider and an actual deploy are built and tested against stand-ins only.
- **Agent locks are per process.** With several workers, one agent can work two tasks at once.
- **OAuth sign-ins** must return to the web process that started them (fine with one web process).
