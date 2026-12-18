"""The dashboard's web server, up before the dashboard is.

Importing Gradio and building the page take seconds, far more on a cold Windows start, and the app also
checks Colab for a GPU left running before it gets there. So the server binds the dashboard port first
and answers with a small "starting" page: it says what the app is doing and turns into the dashboard by
itself once that's ready. Opening the app shows something at once instead of a blank wait.

This module must stay light (no Gradio): it runs before Gradio is imported.
"""

from __future__ import annotations

import asyncio
import contextlib
import html
import logging
from pathlib import Path
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from .. import APP_TITLE
from ..proxy.security import LOOPBACK_NAMES, host_name
from ..proxy.server import bind_loopback

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
STATIC_URL = "/cb-static"
STATUS_PATH = "/cb-starting"  # {"ready": bool, "stage": str}: the starting page polls it
NO_STORE = {"Cache-Control": "no-store"}

# On every response, the dashboard's and the starting page's. No other page may frame the dashboard (a
# hidden frame could trick a click on Start GPU), and images load only from the app itself: should HTML
# ever slip through into a chat, it still can't send the chat to another site through an image.
CSP = ("frame-ancestors 'none'; img-src 'self' data: blob:; media-src 'self' data: blob:; object-src 'none'; "
       "base-uri 'self'; form-action 'self'")
SECURITY_HEADERS = [(b"x-frame-options", b"DENY"), (b"content-security-policy", CSP.encode()),
                    (b"x-content-type-options", b"nosniff"), (b"referrer-policy", b"no-referrer")]
_FRAMED = {"iframe", "frame", "embed", "object"}

ASGIApp = Any


class _EmbeddedServer(uvicorn.Server):
    def capture_signals(self):  # type: ignore[override]
        return contextlib.nullcontext()


class _Lifespan:
    """Runs an ASGI app's start-up and shut-down (Gradio starts its queue there), as a server would."""

    def __init__(self, app: ASGIApp):
        self.app = app
        self._to_app: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._from_app: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None

    async def _run(self) -> None:
        scope = {"type": "lifespan", "asgi": {"version": "3.0", "spec_version": "2.0"}, "state": {}}
        try:
            await self.app(scope, self._to_app.get, self._from_app.put)
        except Exception as exc:
            await self._from_app.put({"type": "lifespan.startup.failed", "message": repr(exc)})

    async def startup(self) -> None:
        self._task = asyncio.create_task(self._run(), name="dashboard-lifespan")
        await self._to_app.put({"type": "lifespan.startup"})
        msg = await self._from_app.get()
        if msg["type"] != "lifespan.startup.complete":
            raise RuntimeError(f"dashboard failed to start: {msg.get('message', '')}")

    async def shutdown(self) -> None:
        if self._task is None or self._task.done():
            return
        await self._to_app.put({"type": "lifespan.shutdown"})
        try:
            await asyncio.wait_for(self._from_app.get(), timeout=5)
        except TimeoutError:
            log.debug("The dashboard took too long to shut down")
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await self._task


class DashboardServer:
    """Serves the starting page on the dashboard port until ``attach`` hands it the dashboard."""

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.stage = "Starting"
        self._app: ASGIApp | None = None
        self._lifespan: _Lifespan | None = None
        self._starting = Starlette(routes=[
            Mount(STATIC_URL, app=StaticFiles(directory=STATIC_DIR), name="cb-static"),
            Route("/{path:path}", self._starting_page, methods=["GET", "HEAD", "POST", "PUT", "DELETE"]),
        ])
        self._server: _EmbeddedServer | None = None
        self._task: asyncio.Task[None] | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    @property
    def ready(self) -> bool:
        return self._app is not None

    def set_stage(self, text: str) -> None:
        """What the starting page says the app is doing."""
        self.stage = text
        log.info("Start-up: %s", text)

    async def open(self, port: int | None = None) -> str:
        """Bind the port and serve the starting page. Returns the dashboard URL."""
        sock = bind_loopback(self.host, self.port if port is None else port)
        self.port = sock.getsockname()[1]
        config = uvicorn.Config(self, interface="asgi3", log_level="warning", access_log=False,
                                timeout_keep_alive=30, lifespan="on", timeout_graceful_shutdown=1,
                                log_config=None)  # use the app's log file (pythonw has no console)
        self._server = _EmbeddedServer(config)
        self._task = asyncio.create_task(self._server.serve(sockets=[sock]), name="ui-server")
        for _ in range(1000):
            if self._server.started:
                break
            if self._task.done():
                self._task.result()
            await asyncio.sleep(0.01)
        else:
            raise RuntimeError("dashboard server did not start")
        return self.url

    async def attach(self, app: ASGIApp) -> None:
        """Start ``app`` (its lifespan) and serve it from now on; the starting page then reloads into it."""
        lifespan = _Lifespan(app)
        await lifespan.startup()
        self._lifespan, self._app = lifespan, app
        self.stage = "Ready"

    async def close(self) -> None:
        if self._server is not None:
            # A browser tab keeps one Gradio event stream open; uvicorn cancels it after the grace period
            # and would log that as an error. We're exiting (the GPU is already released): don't alarm.
            logging.getLogger("uvicorn.error").setLevel(logging.CRITICAL)
            self._server.should_exit = True
        if self._task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        if self._lifespan is not None:  # uvicorn normally ran it already (lifespan.shutdown, below)
            await self._lifespan.shutdown()
        self._server = self._task = self._lifespan = None

    # -- ASGI ----------------------------------------------------------------------------------------
    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "lifespan":
            await self._serve_lifespan(receive, send)
            return
        if scope["type"] == "http":
            send = _with_security_headers(send)
            if _framed_from_elsewhere(scope):
                await PlainTextResponse("The dashboard can't be shown inside another page", status_code=403)(
                    scope, receive, send)
                return
            if scope["path"] == STATUS_PATH:
                await self._status(scope, receive, send)
                return
        if self._app is not None:
            await self._app(scope, receive, send)
        elif scope["type"] == "http":
            await self._starting(scope, receive, send)
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1013})  # try again later

    async def _serve_lifespan(self, receive: Any, send: Any) -> None:
        while True:
            msg = await receive()
            if msg["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif msg["type"] == "lifespan.shutdown":
                if self._lifespan is not None:
                    await self._lifespan.shutdown()
                    self._lifespan = None
                await send({"type": "lifespan.shutdown.complete"})
                return

    async def _status(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        request = Request(scope)
        if host_name(request.headers.get("host")) not in LOOPBACK_NAMES:  # DNS-rebinding guard
            response: Response = PlainTextResponse("Requests must be addressed to localhost", status_code=403)
        else:
            response = JSONResponse({"ready": self.ready, "stage": self.stage}, headers=NO_STORE)
        await response(scope, receive, send)

    async def _starting_page(self, request: Request) -> Response:
        if host_name(request.headers.get("host")) not in LOOPBACK_NAMES:
            return PlainTextResponse("Requests must be addressed to localhost", status_code=403)
        if request.method == "GET" and "text/html" in request.headers.get("accept", ""):
            return HTMLResponse(starting_html(self.stage), headers=NO_STORE)
        return PlainTextResponse(f"{APP_TITLE} is starting", status_code=503, headers={**NO_STORE, "Retry-After": "1"})


def _with_security_headers(send: Any) -> Any:
    async def sender(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.start":
            have = {k.lower() for k, _ in message.get("headers", [])}
            message["headers"] = [*message.get("headers", []), *(h for h in SECURITY_HEADERS if h[0] not in have)]
        await send(message)
    return sender


def _framed_from_elsewhere(scope: dict[str, Any]) -> bool:
    headers = {k.lower(): v.decode("latin-1").lower() for k, v in scope.get("headers", [])}
    return headers.get(b"sec-fetch-dest", "") in _FRAMED and headers.get(b"sec-fetch-site", "") != "same-origin"


def starting_html(stage: str) -> str:
    return STARTING_PAGE.replace("{title}", html.escape(APP_TITLE)).replace("{stage}", html.escape(stage))


# The same ground, type and copper as the dashboard (theme.py), light or dark as the system is. No
# frameworks: it has to show in a few milliseconds. It asks STATUS_PATH what's happening three times a
# second and reloads into the dashboard when it's ready.
STARTING_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="icon" href="/cb-static/favicon.png">
<style>
@font-face { font-family: "Figtree"; src: url("/cb-static/fonts/figtree-latin.woff2") format("woff2");
  font-weight: 300 900; font-display: swap; }
:root { color-scheme: light dark; --ink: #1d1a17; --muted: #6f665e; --accent: #b65a2c;
  --track: rgba(120,100,80,.16); --tile: 0 1px 2px rgba(48,32,20,.08), 0 14px 30px -16px rgba(48,32,20,.35);
  --ground: radial-gradient(1100px 620px at 88% -8%, rgba(255,250,244,.95), transparent 62%),
    radial-gradient(900px 640px at -6% 108%, rgba(214,201,187,.65), transparent 60%),
    linear-gradient(160deg, #efeae4 0%, #e7e1d9 55%, #e4ddd4 100%); }
@media (prefers-color-scheme: dark) {
  :root { --ink: #f2ede7; --muted: #a39a91; --accent: #e3925f; --track: rgba(255,255,255,.08);
    --tile: 0 1px 2px rgba(0,0,0,.3), 0 14px 30px -16px rgba(0,0,0,.7);
    --ground: radial-gradient(1000px 600px at 88% -8%, rgba(70,52,38,.35), transparent 62%),
      linear-gradient(160deg, #161412 0%, #12100f 100%); } }
html, body { height: 100%; margin: 0; }
body { display: grid; place-items: center; background: var(--ground); background-attachment: fixed;
  font-family: "Figtree", system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--ink);
  -webkit-font-smoothing: antialiased; }
main { display: flex; flex-direction: column; align-items: center; gap: 10px; padding: 24px; text-align: center;
  animation: rise 420ms cubic-bezier(.2,.8,.2,1) both; }
img { width: 56px; height: 56px; border-radius: 15px; box-shadow: var(--tile); margin-bottom: 8px; }
h1 { margin: 0; font-size: 19px; font-weight: 600; letter-spacing: -0.015em; }
p { margin: 0; min-height: 1.5em; color: var(--muted); font-size: 14px; line-height: 1.5; max-width: 34ch; }
.bar { width: 168px; height: 3px; margin-top: 10px; border-radius: 99px; background: var(--track); overflow: hidden; }
.bar i { display: block; width: 38%; height: 100%; border-radius: inherit; background: var(--accent);
  animation: slide 1.25s cubic-bezier(.45,0,.25,1) infinite; }
.stopped .bar { visibility: hidden; }
@keyframes slide { from { transform: translateX(-100%); } to { transform: translateX(265%); } }
@keyframes rise { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: reduce) {
  main { animation: none; }
  .bar i { animation: none; width: 100%; opacity: .45; } }
</style>
</head>
<body>
<main role="status" aria-live="polite">
  <img src="/cb-static/mark.png" alt="">
  <h1 id="cb-title">{title} is starting</h1>
  <p id="cb-stage">{stage}</p>
  <div class="bar" aria-hidden="true"><i></i></div>
</main>
<script>
(() => {
  const title = document.getElementById('cb-title'), stage = document.getElementById('cb-stage');
  const since = Date.now();
  let misses = 0;
  const poll = async () => {
    try {
      const r = await fetch('/cb-starting', { cache: 'no-store' });
      const s = await r.json();
      misses = 0;
      if (s.ready) { location.reload(); return; }
      stage.textContent = s.stage + (Date.now() - since > 45000 ? '. This is taking longer than usual.' : '');
    } catch (e) {
      if (++misses >= 15) {  // about 5 seconds without an answer: the app has stopped
        document.body.classList.add('stopped');
        title.textContent = 'The app stopped while starting';
        stage.textContent = 'Open it again. If this keeps happening, the log in the app\\'s data folder says why.';
        return;
      }
    }
    setTimeout(poll, 330);
  };
  setTimeout(poll, 150);
})();
</script>
</body>
</html>
"""
