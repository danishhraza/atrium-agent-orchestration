"""OAuth sign-in for MCP servers that use it (Notion's, for example), built on the official MCP SDK.

The SDK's OAuthClientProvider does the protocol: it discovers the server's authorization server from
its 401 challenge, registers this app as a client (dynamic client registration), runs the
authorization-code flow with PKCE, and refreshes tokens. This module supplies what it needs from us:

  storage          tokens and the client registration, encrypted on the server's row in our database
  redirect_handler receives the provider's sign-in URL; we hand it to the browser
  callback_handler waits until the provider redirects back to /api/mcp/oauth/callback

Sign-in flow:
  1. POST /api/mcp/{id}/connect starts a connection attempt in the background with an interactive
     provider. When the SDK has the sign-in URL, the endpoint returns it and the browser opens it.
  2. The user signs in with the provider, which redirects to /api/mcp/oauth/callback?code&state.
  3. The callback resolves the waiting attempt by its state value; the SDK exchanges the code for
     tokens and stores them; the server is marked connected.

Agents' runs use a non-interactive provider: stored tokens, refreshed as needed. If they can no
longer be refreshed, the run cannot open a browser, so the server is marked needs_sign_in and its
tools are skipped until the user signs in again.

Pending sign-ins are held in this process's memory for 10 minutes, so the callback must reach the
same web process that started the sign-in (true for a single web process, with or without workers).
"""
import asyncio
import json
import secrets
from urllib.parse import parse_qs, urlparse

import httpx
from mcp.client.auth import OAuthClientProvider, TokenStorage
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthToken

from . import security
from .config import settings
from .db import McpServer, session

SIGN_IN_SECONDS = 600


class NeedsSignIn(Exception):
    """The server's tokens are missing or can no longer be refreshed: the user must sign in again."""


def callback_url() -> str:
    return f"{settings.public_url.rstrip('/')}/api/mcp/oauth/callback"


def client_metadata() -> OAuthClientMetadata:
    return OAuthClientMetadata(client_name="Atrium", redirect_uris=[callback_url()],
                               grant_types=["authorization_code", "refresh_token"], response_types=["code"],
                               token_endpoint_auth_method="none")


class DbTokenStorage(TokenStorage):
    """The SDK's token storage, kept encrypted on the server's row."""

    def __init__(self, server_id: str):
        self.server_id = server_id

    def _load(self, field: str) -> dict | None:
        with session() as s:
            raw = getattr(s.get(McpServer, self.server_id), field)
        return json.loads(security.decrypt(raw)) if raw else None

    def _save(self, field: str, value: dict) -> None:
        with session() as s:
            server = s.get(McpServer, self.server_id)
            setattr(server, field, security.encrypt(json.dumps(value)))
            s.add(server)
            s.commit()

    async def get_tokens(self) -> OAuthToken | None:
        data = self._load("oauth_tokens")
        return OAuthToken.model_validate(data) if data else None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        self._save("oauth_tokens", tokens.model_dump(mode="json", exclude_none=True))

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        data = self._load("oauth_client")
        return OAuthClientInformationFull.model_validate(data) if data else None

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        self._save("oauth_client", client_info.model_dump(mode="json", exclude_none=True))


def set_status(server_id: str, status: str) -> None:
    with session() as s:
        server = s.get(McpServer, server_id)
        if server:
            server.oauth_status = status
            s.add(server)
            s.commit()


def runtime_auth(server: McpServer) -> OAuthClientProvider:
    """For agents' runs: stored tokens only. Needing a browser here means the sign-in has lapsed."""
    async def no_browser(url: str) -> None:
        set_status(server.id, "needs_sign_in")
        raise NeedsSignIn(f"{server.name} needs you to sign in again (Settings, Tool servers).")

    async def no_callback() -> tuple[str, str | None]:
        raise NeedsSignIn(f"{server.name} needs you to sign in again.")

    return OAuthClientProvider(server.url, client_metadata(), DbTokenStorage(server.id), no_browser, no_callback)


async def wants_oauth(url: str) -> bool:
    """Does the server answer an anonymous MCP request with an OAuth (Bearer) challenge?"""
    body = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "atrium", "version": "1"}}}
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(url, json=body, headers={"Accept": "application/json, text/event-stream"})
    except httpx.HTTPError:
        return False
    return resp.status_code == 401 and "bearer" in resp.headers.get("www-authenticate", "").lower()


# ------------------------------ interactive sign-in ------------------------------

_pending: dict[str, asyncio.Future] = {}  # OAuth state -> future the callback resolves with (code, state)


async def start_sign_in(server: McpServer, connect) -> str:
    """Begin signing in to `server`. Returns the provider's sign-in URL for the browser.

    `connect(auth)` opens an MCP connection using the given httpx auth (it lists the server's tools);
    it runs in the background and completes once the user has signed in.
    """
    url_ready: asyncio.Future = asyncio.get_running_loop().create_future()
    answer: asyncio.Future = asyncio.get_running_loop().create_future()
    state_box: dict[str, str] = {}

    async def redirect_handler(authorize_url: str) -> None:
        state = parse_qs(urlparse(authorize_url).query).get("state", [secrets.token_urlsafe(8)])[0]
        state_box["state"] = state
        _pending[state] = answer
        if not url_ready.done():
            url_ready.set_result(authorize_url)

    async def callback_handler() -> tuple[str, str | None]:
        try:
            return await asyncio.wait_for(answer, SIGN_IN_SECONDS)
        finally:
            _pending.pop(state_box.get("state", ""), None)

    provider = OAuthClientProvider(server.url, client_metadata(), DbTokenStorage(server.id),
                                   redirect_handler, callback_handler, timeout=SIGN_IN_SECONDS)

    async def attempt():
        try:
            await connect(provider)
            set_status(server.id, "connected")
        except Exception as e:  # noqa: BLE001 - any failure leaves the server waiting for a sign-in
            set_status(server.id, "needs_sign_in")
            if not url_ready.done():
                url_ready.set_exception(e)

    task = asyncio.get_running_loop().create_task(attempt())
    _background.add(task)
    task.add_done_callback(_background.discard)
    return await asyncio.wait_for(url_ready, 60)


_background: set[asyncio.Task] = set()


def finish_sign_in(code: str, state: str) -> bool:
    """Called by the OAuth callback route. False if no sign-in is waiting for this state."""
    future = _pending.get(state)
    if not future or future.done():
        return False
    future.set_result((code, state))
    return True
