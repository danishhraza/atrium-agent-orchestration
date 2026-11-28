# One image for the web process and the worker. Build: docker build -t atrium .
# Web:    docker run -p 8000:8000 --env-file backend/.env atrium
# Worker: docker run --env-file backend/.env atrium python -m app.worker

FROM node:22-slim AS ui
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.6.11 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 PATH="/app/backend/.venv/bin:$PATH"
WORKDIR /app/backend
COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY backend/ ./
COPY --from=ui /app/frontend/dist /app/frontend/dist
RUN useradd --create-home atrium && mkdir -p data && chown -R atrium data
USER atrium
EXPOSE 8000
# Migrations run on startup. --proxy-headers: hosts terminate TLS in front of the app.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
