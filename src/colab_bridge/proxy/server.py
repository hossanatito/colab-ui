"""The local Ollama-compatible endpoint (plan track 2B).

Clients (VS Code extensions, Open WebUI, scripts) talk to
``http://127.0.0.1:11434`` exactly as they would to a local Ollama. Every
path is forwarded to Ollama on the GPU, streamed through unbuffered, and
tapped on the way past for the request log, chat history and tok/s.

While the GPU is off:

* ``/`` and model listings (``/api/tags``, ``/v1/models``, ``/api/version``,
  ``/api/ps``, ``/api/show``) are answered locally from the last known
  answers, so clients can populate their model pickers for 0 units;
* inference requests wake the GPU (see :mod:`.wake`) and wait for it; SSE
  streams get keep-alive comments while they wait;
* everything else gets an Ollama-shaped (or OpenAI-shaped, for ``/v1``) 503.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import json
import logging
import re
import socket
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Route

from ..backends.base import RuntimeGone
from ..config import IS_WINDOWS, data_dir
from .capture import Kind, RequestInfo, StreamTap, client_name, inspect_request
from .security import AccessPolicy
from .wake import WakeFailed, WakeRefused

if TYPE_CHECKING:
    from ..controller import AppController

log = logging.getLogger(__name__)

ALL_METHODS = ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
MAX_BODY = 64 << 20  # images in chat requests are base64: allow generous bodies
BIG_BODY = 1 << 20  # parsed off the event loop
KEEPALIVE_SECONDS = 10.0
HOP_BY_HOP = frozenset({"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer",
                        "transfer-encoding", "upgrade"})
DROP_REQUEST_HEADERS = HOP_BY_HOP | {"host", "authorization", "x-api-key", "content-length", "accept-encoding",
                                     "origin", "referer", "cookie"}
DROP_RESPONSE_HEADERS = HOP_BY_HOP | {"content-length", "server", "date"}
CACHED_GETS = frozenset({"/api/tags", "/api/version", "/v1/models"})
OLLAMA_BANNER = "Ollama is running"
# Ollama and OpenAI paths, model names included (hf.co/user/model:Q4_K_M): nothing that needs decoding.
SAFE_PATH = re.compile(r"/[A-Za-z0-9._~:@+\-/]*")
SAFE_HEADER_LIST = re.compile(r"[A-Za-z0-9\-]+(\s*,\s*[A-Za-z0-9\-]+)*")
UPSTREAM_TIMEOUT = httpx.Timeout(connect=20.0, read=None, write=120.0, pool=20.0)


def proxy_cache_path() -> Path:
    return data_dir() / "proxy_cache.json"


class ResponseCache:
    """Last good answers to listing calls, kept on disk so they survive restarts."""

    def __init__(self, path: Path | None = None):
        self.path = path or proxy_cache_path()
        try:
            self.data: dict[str, Any] = json.loads(self.path.read_text("utf-8"))
        except (OSError, ValueError):
            self.data = {}

    def get(self, key: str) -> Any:
        return self.data.get(key)

    def put(self, key: str, value: Any) -> None:
        if self.data.get(key) == value:
            return
        self.data[key] = value
        try:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data), "utf-8")
            tmp.replace(self.path)
        except OSError as exc:
            log.debug("Could not save proxy cache: %s", exc)


def error_response(openai: bool, status: int, message: str, *, retry_after: int | None = None,
                   headers: dict[str, str] | None = None) -> JSONResponse:
    """Errors in the shape the client expects: Ollama ``{"error": "..."}`` or OpenAI's object."""
    body: dict[str, Any]
    if openai:
        kind = {401: "authentication_error", 403: "permission_error", 413: "invalid_request_error",
                503: "service_unavailable"}.get(status, "api_error")
        body = {"error": {"message": message, "type": kind, "code": status}}
    else:
        body = {"error": message}
    h = dict(headers or {})
    if retry_after is not None:
        h["Retry-After"] = str(retry_after)
    return JSONResponse(body, status_code=status, headers=h)


def sse_error(message: str) -> bytes:
    return b"data: " + json.dumps({"error": {"message": message, "type": "service_unavailable"}}).encode() + b"\n\n"


class Exchange:
    """One request's bookkeeping: activity, timing, log row, history, events. Finishes exactly once."""

    def __init__(self, proxy: ProxyApp, method: str, path: str, info: RequestInfo, client: str):
        self.proxy, self.method, self.path, self.info, self.client = proxy, method, path, info, client
        self.started = time.perf_counter()
        self.status: int | None = None
        self.error: str | None = None
        self.tap: StreamTap | None = None
        self._done = False
        self._active = info.kind.counts_as_activity
        if self._active:
            proxy.ctrl.activity.begin()

    def finish(self) -> None:
        if self._done:
            return
        self._done = True
        ctrl = self.proxy.ctrl
        if self._active:
            ctrl.activity.end()
        now = time.perf_counter()
        r = self.tap.finish(now) if self.tap else None
        if r and r.error and not self.error:
            self.error = r.error
        info, settings = self.info, ctrl.settings
        thread_id = None
        try:
            if r and self.status == 200 and (r.text or r.thinking or r.tool_calls) and settings.save_external_chats:
                msgs: list[dict[str, Any]] = []
                if info.save_as_chat:
                    msgs = info.messages
                elif info.kind is Kind.COMPLETION and settings.save_completion_requests and info.prompt:
                    msgs = [{"role": "user", "content": info.prompt}]
                if msgs:
                    thread_id = ctrl.store.record_external_turn(
                        self.client, info.model, msgs, r.text, thinking=r.thinking or None, tool_calls=r.tool_calls,
                        eval_count=r.eval_count, eval_ms=r.eval_ms, prompt_tokens=r.prompt_tokens,
                        ttft_ms=r.ttft_ms, tok_per_s=r.tok_per_s)
            if info.kind is not Kind.META or self.status != 200:
                ctrl.store.log_request(method=self.method, path=self.path, client=self.client, model=info.model,
                                       status=self.status, duration_ms=round((now - self.started) * 1000, 1),
                                       ttft_ms=r.ttft_ms if r else None, eval_count=r.eval_count if r else None,
                                       tok_per_s=r.tok_per_s if r else None, kind=info.kind.value,
                                       thread_id=thread_id, error=self.error)
        except Exception:
            log.exception("Could not record request %s %s", self.method, self.path)
        if r and r.tok_per_s and info.kind in (Kind.CHAT, Kind.COMPLETION):
            ctrl.last_tok_s = r.tok_per_s
        ctrl.bus.publish("proxy.request", method=self.method, path=self.path, client=self.client,
                         model=info.model, status=self.status, kind=info.kind.value,
                         tok_per_s=r.tok_per_s if r else None, thread_id=thread_id)


class ExchangeStream(StreamingResponse):
    """A streaming response that always closes its generator (and so finishes its Exchange)."""

    async def __call__(self, scope, receive, send) -> None:  # type: ignore[override]
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.body_iterator.aclose()  # type: ignore[attr-defined]


class RefusalLog:
    """Refused requests, logged in full at first and then as a count once a minute.

    Any web page can fire thousands of requests at the API; one line each would rotate the real
    diagnostics out of the log.
    """

    FULL = 20  # per minute, before counting instead
    PERIOD_S = 60.0

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._since = clock()
        self._count = 0

    def note(self, what: str) -> None:
        now = self._clock()
        if now - self._since >= self.PERIOD_S:
            if self._count > self.FULL:
                log.info("Refused %d more requests in the last minute", self._count - self.FULL)
            self._since, self._count = now, 0
        self._count += 1
        if self._count <= self.FULL:
            log.info("Refused %s", what)


class ProxyApp:
    def __init__(self, ctrl: AppController, *, cache: ResponseCache | None = None,
                 extra_origins: tuple[str, ...] = ()):
        self.ctrl = ctrl
        self.cache = cache or ResponseCache()
        self.extra_origins = extra_origins
        self._client: httpx.AsyncClient | None = None
        self._client_rid: str | None = None
        self._refusals = RefusalLog()
        self.app = Starlette(routes=[Route("/{path:path}", self.handle, methods=ALL_METHODS)])

    # ------------------------------------------------------------ helpers
    @property
    def policy(self) -> AccessPolicy:
        s = self.ctrl.settings
        ui = (f"http://127.0.0.1:{s.ui_port}", f"http://localhost:{s.ui_port}")
        return AccessPolicy(api_key=self.ctrl.api_key, require_key=s.require_api_key,
                            allowed_origins=[*s.allowed_origins, *ui, *self.extra_origins])

    def _cors(self, policy: AccessPolicy, origin: str | None, requested: str | None = None) -> dict[str, str]:
        if not origin or not policy.origin_allowed(origin):
            return {}
        # Echo what an allowed page asks for (the OpenAI SDKs send x-stainless-* headers), else the basics.
        allow = requested if requested and SAFE_HEADER_LIST.fullmatch(requested) else \
            "Authorization, Content-Type, x-api-key"
        return {"Access-Control-Allow-Origin": origin, "Vary": "Origin",
                "Access-Control-Allow-Methods": ", ".join(ALL_METHODS),
                "Access-Control-Allow-Headers": allow,
                "Access-Control-Max-Age": "600"}

    def _upstream(self) -> httpx.AsyncClient:
        handle = self.ctrl.runtime.handle
        if handle is None:
            raise RuntimeGone("no active runtime")
        if self._client is None or self._client_rid != handle.runtime_id:
            old = self._client
            self._client = self.ctrl.runtime.client(timeout=UPSTREAM_TIMEOUT)  # type: ignore[arg-type]
            self._client_rid = handle.runtime_id
            if old is not None:
                asyncio.get_running_loop().create_task(old.aclose())
        return self._client

    async def _read_body(self, request: Request) -> bytes | None:
        chunks, size = [], 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_BODY:
                return None
            chunks.append(chunk)
        return b"".join(chunks)

    def _forward_headers(self, request: Request) -> dict[str, str]:
        h = {k: v for k, v in request.headers.items() if k.lower() not in DROP_REQUEST_HEADERS}
        h["accept-encoding"] = "identity"  # so the tap sees plain text and nothing is re-buffered
        return h

    @staticmethod
    def _response_headers(resp: httpx.Response, cors: dict[str, str]) -> dict[str, str]:
        h = {k: v for k, v in resp.headers.items() if k.lower() not in DROP_RESPONSE_HEADERS}
        h.update(cors)
        return h

    # ------------------------------------------------------------ entry point
    async def handle(self, request: Request) -> Response:
        method, path = request.method, request.url.path
        headers = request.headers
        origin = headers.get("origin")
        openai = path.startswith("/v1/")
        # One path for checking, classifying and forwarding: anything that could be read two ways
        # ("//x/api/chat", an encoded "?", "..") is refused rather than normalised.
        if not SAFE_PATH.fullmatch(path) or "//" in path or "/./" in path or "/../" in path or path.endswith(
                ("/.", "/..")):
            return error_response(openai, 400, "Malformed request path")
        policy = self.policy
        denied = policy.check(method=method, path=path, host=headers.get("host"), origin=origin,
                              authorization=headers.get("authorization"), x_api_key=headers.get("x-api-key"),
                              fetch_site=headers.get("sec-fetch-site"))
        if denied:
            self._refusals.note(f"{method} {path} from {headers.get('user-agent')}: {denied.message}")
            return error_response(openai, denied.status, denied.message)
        cors = self._cors(policy, origin, headers.get("access-control-request-headers"))
        if method == "OPTIONS":
            return Response(status_code=204, headers=cors)
        if path == "/" and method in ("GET", "HEAD"):
            return PlainTextResponse(OLLAMA_BANNER, headers=cors)

        try:
            body = await self._read_body(request)
        except ClientDisconnect:
            return Response(status_code=499)
        if body is None:
            return error_response(openai, 413, f"Request body is larger than {MAX_BODY >> 20} MB", headers=cors)

        if len(body) > BIG_BODY:  # parsing a request with large images takes a while: not on the event loop
            info = await asyncio.to_thread(inspect_request, path, body, headers.get("content-type"))
        else:
            info = inspect_request(path, body, headers.get("content-type"))
        if method != "POST" and info.kind is not Kind.META:
            info.kind = Kind.META  # only a POST runs a model: a GET to /api/chat must not wake or keep the GPU
        client = client_name(headers.get("user-agent"))
        ex = Exchange(self, method, path, info, client)
        response: Response | None = None
        try:
            response = await self._serve(request, body, ex, cors)
            ex.status = ex.status or response.status_code
            return response
        finally:
            if not isinstance(response, ExchangeStream):
                ex.finish()

    async def _serve(self, request: Request, body: bytes, ex: Exchange, cors: dict[str, str]) -> Response:
        info, path, method = ex.info, ex.path, ex.method
        if not self.ctrl.runtime.ready:
            offline = self._offline_answer(method, path, info, cors)
            if offline is not None:
                return offline
            if not info.kind.is_inference:
                return error_response(info.openai, 503, "The GPU is off. Start it from the dashboard "
                                                        "(or send a chat request to start it automatically).",
                                      retry_after=60, headers=cors)
            try:
                self.ctrl.wake.begin(ex.client, model=info.model)
            except WakeRefused as exc:
                ex.error = str(exc)
                return error_response(info.openai, 503, str(exc), retry_after=exc.retry_after, headers=cors)
            wait = self.ctrl.settings.wake_wait_seconds
            if wait <= 0:
                return error_response(info.openai, 503, "The GPU is starting. Try again in a couple of minutes.",
                                      retry_after=120, headers=cors)
            if info.openai and info.stream:
                return ExchangeStream(self._wait_then_relay_sse(request, body, ex, wait),
                                      media_type="text/event-stream",
                                      headers={**cors, "Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
            try:
                await self.ctrl.wake.ensure_ready(ex.client, model=info.model, wait_s=wait)
            except (WakeRefused, WakeFailed) as exc:
                ex.error = str(exc)
                return error_response(info.openai, 503, f"The GPU didn't start: {exc}", headers=cors)
            except TimeoutError:
                ex.error = "wake timeout"
                return error_response(info.openai, 503, "The GPU is still starting. Try again shortly.",
                                      retry_after=60, headers=cors)
        return await self._forward(request, body, ex, cors)

    # ------------------------------------------------------------ offline answers
    def _offline_answer(self, method: str, path: str, info: RequestInfo, cors: dict[str, str]) -> Response | None:
        h = {**cors, "X-Bridge-Offline": "1"}
        if method in ("GET", "HEAD"):
            if path == "/api/ps":
                return JSONResponse({"models": []}, headers=h)
            if path in CACHED_GETS:
                cached = self.cache.get(path)
                if cached is None:
                    cached = self._synthesise(path)
                return JSONResponse(cached, headers=h)
        if method == "POST" and path == "/api/show" and info.model:
            cached = self.cache.get(f"show:{info.model}")
            if cached is not None:
                return JSONResponse(cached, headers=h)
        return None

    def _synthesise(self, path: str) -> Any:
        """First run, nothing cached yet: list the default model so pickers aren't empty."""
        model = self.ctrl.settings.default_model
        if path == "/api/version":
            return {"version": "0.0.0"}
        if path == "/v1/models":
            return {"object": "list", "data": [{"id": model, "object": "model", "created": 0, "owned_by": "library"}]}
        return {"models": [{"name": model, "model": model, "size": 0, "digest": "", "details": {}}]}

    # ------------------------------------------------------------ forwarding
    async def _open(self, request: Request, body: bytes) -> httpx.Response:
        client = self._upstream()
        url = request.url.path + (f"?{request.url.query}" if request.url.query else "")  # path checked in handle()
        req = client.build_request(request.method, url, headers=self._forward_headers(request), content=body)
        return await client.send(req, stream=True)

    async def _forward(self, request: Request, body: bytes, ex: Exchange, cors: dict[str, str]) -> Response:
        openai = ex.info.openai
        try:
            resp = await self._open(request, body)
        except RuntimeGone:
            ex.error = "runtime gone"
            return error_response(openai, 503, "The GPU runtime has stopped.", retry_after=60, headers=cors)
        except httpx.TransportError as exc:
            ex.error = f"upstream unreachable: {exc!r}"
            log.warning("Upstream Ollama unreachable for %s %s: %r", ex.method, ex.path, exc)
            return error_response(openai, 502, "Can't reach Ollama on the GPU right now.", headers=cors)
        ex.status = resp.status_code
        headers = self._response_headers(resp, cors)

        # Small listing answers: read whole, remember them for when the GPU is off.
        cache_key = None
        if ex.method == "GET" and ex.path in CACHED_GETS:
            cache_key = ex.path
        elif ex.method == "POST" and ex.path == "/api/show" and ex.info.model:
            cache_key = f"show:{ex.info.model}"
        if cache_key or ex.method == "HEAD":
            try:
                content = await resp.aread()
            finally:
                await resp.aclose()
            if cache_key and resp.status_code == 200:
                with contextlib.suppress(ValueError):
                    self.cache.put(cache_key, json.loads(content))
            return Response(content, status_code=resp.status_code, headers=headers)

        headers.setdefault("Cache-Control", "no-cache")
        headers["X-Accel-Buffering"] = "no"
        return ExchangeStream(self._relay(resp, ex), status_code=resp.status_code, headers=headers)

    async def _relay(self, resp: httpx.Response, ex: Exchange) -> AsyncIterator[bytes]:
        ex.tap = StreamTap(resp.headers.get("content-type"), ex.started)
        try:
            async for chunk in resp.aiter_raw():
                try:
                    ex.tap.feed(chunk, time.perf_counter())
                except Exception as exc:  # the tap only reads along: a parse bug must never break the client's stream
                    if not ex.error:
                        ex.error = f"tap: {exc!r}"[:200]
                        log.warning("Couldn't read the stream for %s %s: %r", ex.method, ex.path, exc)
                if ex._active:
                    self.ctrl.activity.touch()  # still producing: not idle, not stalled
                yield chunk
        except httpx.TransportError as exc:
            ex.error = f"upstream stream broke: {exc!r}"
            log.warning("Upstream stream broke for %s %s: %r", ex.method, ex.path, exc)
        finally:
            await resp.aclose()
            ex.finish()

    async def _wait_then_relay_sse(self, request: Request, body: bytes, ex: Exchange,
                                   wait: float) -> AsyncIterator[bytes]:
        """OpenAI SSE request while the GPU boots: hold the stream open with comments, then relay."""
        try:
            task = asyncio.ensure_future(self.ctrl.wake.ensure_ready(ex.client, model=ex.info.model, wait_s=wait))
            try:
                while True:
                    done, _ = await asyncio.wait({task}, timeout=KEEPALIVE_SECONDS)
                    if done:
                        break
                    yield b": waking the GPU\n\n"
                task.result()
            except (WakeRefused, WakeFailed, TimeoutError) as exc:
                ex.status, ex.error = 503, f"wake: {exc or 'timeout'}"
                yield sse_error(f"The GPU didn't start: {exc or 'timed out'}")
                yield b"data: [DONE]\n\n"
                return
            finally:
                if not task.done():
                    task.cancel()
            try:
                resp = await self._open(request, body)
            except (RuntimeGone, httpx.TransportError) as exc:
                ex.status, ex.error = 502, f"upstream: {exc!r}"
                yield sse_error("Can't reach Ollama on the GPU right now.")
                yield b"data: [DONE]\n\n"
                return
            ex.status = resp.status_code
            if resp.status_code != 200:
                try:
                    raw = await resp.aread()
                finally:
                    await resp.aclose()
                ex.error = raw.decode("utf-8", "replace")[:500]
                yield sse_error(f"Ollama returned {resp.status_code}: {ex.error}")
                yield b"data: [DONE]\n\n"
                return
            async with contextlib.aclosing(self._relay(resp, ex)) as relay:
                async for chunk in relay:
                    yield chunk
        finally:
            ex.finish()

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


# ---------------------------------------------------------------------------- server

class PortInUse(OSError):
    pass


def bind_loopback(host: str, port: int) -> socket.socket:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        if IS_WINDOWS:
            # Stop another process from binding the same port on top of us.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)  # type: ignore[attr-defined]
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        sock.listen(128)
        sock.setblocking(False)
    except OSError as exc:
        sock.close()
        if exc.errno in (errno.EADDRINUSE, errno.EACCES, getattr(errno, "WSAEADDRINUSE", -1), 10013, 10048):
            raise PortInUse(exc.errno, f"port {port} is in use") from exc
        raise
    return sock


async def probe_ollama(host: str, port: int, wait_s: float = 2.0) -> str | None:
    """Version string if an Ollama (or this bridge) answers on ``host:port``."""
    try:
        async with httpx.AsyncClient(timeout=wait_s) as c:
            r = await c.get(f"http://{host}:{port}/api/version")
            if r.status_code == 200:
                return str(r.json().get("version", "unknown"))
    except (httpx.HTTPError, ValueError):
        pass
    return None


class _EmbeddedServer(uvicorn.Server):
    def capture_signals(self):  # type: ignore[override]
        return contextlib.nullcontext()  # the app owns shutdown (tray, console handler)


class ProxyServer:
    """Runs :class:`ProxyApp` inside the app's event loop on 127.0.0.1."""

    def __init__(self, ctrl: AppController, proxy: ProxyApp | None = None):
        self.ctrl = ctrl
        self.proxy = proxy or ProxyApp(ctrl)
        self._server: _EmbeddedServer | None = None
        self._task: asyncio.Task[None] | None = None
        self.port: int | None = None
        self.conflict: str | None = None  # explains why we're not on the preferred port

    @property
    def url(self) -> str:
        return f"http://{self.ctrl.settings.proxy_host}:{self.port}"

    def _avoid_preferred(self) -> bool:
        """With the local backend, never shadow the Ollama we forward to."""
        from ..config import BackendKind

        s = self.ctrl.settings
        if s.backend != BackendKind.LOCAL:
            return False
        target = httpx.URL(s.local_ollama_url)
        return target.port == s.proxy_port and target.host in ("127.0.0.1", "localhost", "::1")

    async def _bind(self) -> socket.socket:
        s = self.ctrl.settings
        host = s.proxy_host
        if not self._avoid_preferred():
            try:
                return bind_loopback(host, s.proxy_port)
            except PortInUse:
                version = await probe_ollama(host, s.proxy_port)
                self.conflict = (f"A local Ollama ({version}) is already using port {s.proxy_port}"
                                 if version else f"Port {s.proxy_port} is used by another program")
        else:
            self.conflict = f"Port {s.proxy_port} belongs to the local Ollama this app forwards to"
        log.warning("%s; serving on port %d instead", self.conflict, s.proxy_port_fallback)
        return bind_loopback(host, s.proxy_port_fallback)

    async def start(self) -> str:
        if self._task is not None:
            return self.url
        sock = await self._bind()
        self.port = sock.getsockname()[1]
        config = uvicorn.Config(self.proxy.app, log_level="warning", lifespan="off", access_log=False,
                                timeout_keep_alive=30, timeout_graceful_shutdown=5,
                                log_config=None)  # use the app's log file (pythonw has no console)
        self._server = _EmbeddedServer(config)
        self._task = asyncio.create_task(self._server.serve(sockets=[sock]), name="proxy-server")
        for _ in range(500):
            if self._server.started:
                break
            if self._task.done():
                self._task.result()
            await asyncio.sleep(0.01)
        else:
            raise RuntimeError("proxy server did not start")
        log.info("Local API listening on %s", self.url)
        self.ctrl.bus.publish("proxy.started", url=self.url, conflict=self.conflict)
        return self.url

    async def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        await self.proxy.aclose()
        self._server = self._task = None
