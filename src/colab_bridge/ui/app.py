"""The dashboard: Gradio 6 Blocks mounted on FastAPI, served on 127.0.0.1:7860."""

from __future__ import annotations

import collections
import html
import logging
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import gradio as gr
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.responses import PlainTextResponse

from .. import APP_TITLE
from ..attachments import attachments_dir
from ..config import data_dir
from ..proxy.security import LOOPBACK_NAMES, host_name, normalise_origin
from . import chat_tab, guide_tab, health_tab, logs_tab, sidebar, views, wizard
from .server import STATIC_DIR, STATIC_URL, DashboardServer
from .theme import CSS, HEAD, make_theme

if TYPE_CHECKING:
    from ..controller import AppController

log = logging.getLogger(__name__)
STATUS_SECONDS = 5.0


class ToastFeed:
    """Notices for every open tab, not just the first to ask: each tab keeps its own place in the feed.

    One bus subscription for the server; a tab's cursor lives in its session state. Notices older than
    ``MAX_AGE_S`` aren't shown, so a tab opened later doesn't get a pile of stale warnings.
    """

    MAX_AGE_S = 120.0

    def __init__(self, ctrl: AppController):
        self._sub = ctrl.bus.subscribe("toast", "idle.warning", "budget.warning", "proxy.started", "auth.expired")
        self._items: collections.deque[tuple[int, float, str, dict[str, Any]]] = collections.deque(maxlen=50)
        self._seq = 0

    def _pull(self) -> None:
        for ev in self._sub.drain():
            self._seq += 1
            self._items.append((self._seq, time.monotonic(), ev.topic, ev.data))

    def since(self, cursor: int | None) -> tuple[list[tuple[str, dict[str, Any]]], int]:
        self._pull()
        if cursor is None:  # a tab that just opened starts from recent notices only
            cursor = 0
        now = time.monotonic()
        new = [(topic, data) for seq, at, topic, data in self._items if seq > cursor and now - at < self.MAX_AGE_S]
        return new, self._seq


def build_ui(ctrl: AppController) -> gr.Blocks:
    ui = SimpleNamespace()
    toasts = ToastFeed(ctrl)
    page = ui.page = "setup" if wizard.needs_setup(ctrl) else "chat"
    with gr.Blocks(title=APP_TITLE, fill_width=True) as demo:
        ui.demo = demo
        with gr.Row(equal_height=False, elem_id="cb-shell"):
            with gr.Column(scale=0, min_width=240, elem_id="cb-rail"):
                sidebar.build(ctrl, ui, page)
            with gr.Column(scale=1, min_width=0, elem_id="cb-main"):
                ui.header = gr.HTML(_header(ctrl))
                # The rail's menu picks the page; Gradio's own tab bar is hidden (theme.CSS).
                with gr.Tabs(selected=page, elem_id="cb-tabs") as ui.tabs:
                    with gr.Tab("Chat", id="chat") as ui.tab_chat:
                        chat_tab.build(ctrl, ui)
                    with gr.Tab("GPUs & Models", id="guide") as ui.tab_guide:
                        guide_tab.build(ctrl, ui)
                    with gr.Tab("API & Logs", id="logs") as ui.tab_logs:
                        logs_tab.build(ctrl, ui)
                    with gr.Tab("Health", id="health") as ui.tab_health:
                        health_tab.build(ctrl, ui)
                    with gr.Tab("Setup", id="setup") as ui.tab_setup:
                        wizard.build(ctrl, ui)
        ui.timer = gr.Timer(STATUS_SECONDS)
        ui.toast_cursor = gr.State(None)  # this tab's place in the toast feed
        # The sign-in this tab's GPU list was made for (set when the page loads, which loads the list).
        ui.sign_in_seen = gr.State(lambda: ctrl.sign_in_generation)
        ui.tick_cache = gr.State(None)  # last (header, button_states, ready) sent to this tab
        ui.nav.change(lambda p: gr.Tabs(selected=p), ui.nav, ui.tabs)

        sidebar.wire(ctrl, ui)
        chat_tab.wire(ctrl, ui)
        guide_tab.wire(ctrl, ui)
        logs_tab.wire(ctrl, ui)
        wizard.wire(ctrl, ui)
        health_tab.wire(ctrl, ui)

        async def tick(cursor: int | None, seen: int | None, cache: Any, model: str | None) -> tuple[Any, ...]:
            notices, cursor = toasts.since(cursor)
            for topic, data in notices:
                _notify(topic, data)
            hdr = _header(ctrl)
            ready = ctrl.runtime.ready
            btns = sidebar.button_states(ctrl)
            pull = views.pull_status_md(ctrl, model)
            await ctrl.refresh_sign_in()  # signed in (or out) since the last look, e.g. with gcloud
            sign_in_changed = ctrl.sign_in_generation != (seen or 0)
            prev_hdr, prev_btns, prev_ready, prev_pull = cache if cache is not None else (None, None, None, None)
            hdr_out = hdr if hdr != prev_hdr else gr.update()
            btn_outs = [b if prev_btns is None or b != prev_btns[i] else gr.update() for i, b in enumerate(btns)]
            if sign_in_changed:  # every open tab reloads its list, not just the first
                choices, value = await sidebar.accelerator_choices(ctrl)
                btn_outs[3] = {**btns[3], **gr.update(choices=choices, value=value)}
            speed_out = gr.update(visible=ready) if ready != prev_ready else gr.update()
            pull_out = pull if pull != prev_pull else gr.update()
            return (hdr_out, *btn_outs, speed_out, pull_out, cursor, ctrl.sign_in_generation,
                    (hdr, btns, ready, pull))

        live = [ui.header, ui.start_btn, ui.stop_btn, ui.cancel_btn, ui.accel, ui.load_btn, ui.guide_speed,
                ui.pull_status, ui.toast_cursor, ui.sign_in_seen, ui.tick_cache]
        state_in = [ui.toast_cursor, ui.sign_in_seen, ui.tick_cache, ui.model]
        ui.timer.tick(tick, state_in, live, show_progress="hidden")
        for btn in (ui.start_btn, ui.stop_btn, ui.cancel_btn):
            btn.click(tick, state_in, live, show_progress="hidden")
        demo.load(tick, state_in, live)
    demo.parts = ui  # type: ignore[attr-defined]  # for tests
    return demo


def _header(ctrl: AppController) -> str:
    return views.header_html(ctrl.snapshot(), auto_start=ctrl.settings.auto_start_on_request)


def _notify(topic: str, data: dict[str, Any]) -> None:
    """Toasts render HTML, and their text can carry a client's User-Agent or an error from Ollama."""
    data = {k: html.escape(v, quote=False) if isinstance(v, str) else v for k, v in data.items()}
    if topic == "toast":
        (gr.Warning if data.get("level") == "warning" else gr.Info)(data.get("text", ""))
    elif topic == "idle.warning":
        gr.Warning(f"No activity: the GPU stops in about {data.get('seconds_left', 60)} s to save units.")
    elif topic == "budget.warning":
        gr.Warning(f"This session has used {data['used']:.1f} of your {data['cap']:g}-unit cap.")
    elif topic == "auth.expired":
        gr.Warning("Google signed you out. Open the Setup tab to sign in again.")
    elif topic == "proxy.started" and data.get("conflict"):
        gr.Info(f"{data['conflict']}; the local API is on {data['url']}.")


def _own_origins(request: Any) -> set[str]:
    port = (request.scope.get("server") or ("", None))[1]
    return {f"http://{h}:{port}" for h in ("127.0.0.1", "localhost", "[::1]")}


def create_web_app(ctrl: AppController, demo: gr.Blocks | None = None) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def loopback_only(request, call_next):
        # DNS-rebinding guard, as on the proxy.
        if host_name(request.headers.get("host")) not in LOOPBACK_NAMES:
            return PlainTextResponse("Requests must be addressed to localhost", status_code=403)
        # Gradio trusts every localhost origin, any port: a page from a local dev server could read the
        # API key from /config or press Start. Only the dashboard's own pages may call it from a browser.
        origin = request.headers.get("origin")
        if origin is not None and normalise_origin(origin) not in _own_origins(request):
            return PlainTextResponse("Cross-origin requests to the dashboard are not allowed", status_code=403)
        if origin is None and request.headers.get("sec-fetch-site", "").lower() in ("cross-site", "same-site") \
                and request.headers.get("sec-fetch-mode", "").lower() != "navigate":
            return PlainTextResponse("Cross-origin requests to the dashboard are not allowed", status_code=403)
        return await call_next(request)

    app.mount(STATIC_URL, StaticFiles(directory=STATIC_DIR), name="cb-static")  # bundled fonts
    demo = demo or build_ui(ctrl)
    return gr.mount_gradio_app(app, demo, path="/", theme=make_theme(), css=CSS, head=HEAD, footer_links=[],
                               ssr_mode=False, show_error=True, max_file_size="20mb",  # the largest attachment
                               # Chat exports and files sent in chats live in the data folder (%APPDATA% on
                               # Windows), which Gradio otherwise refuses to serve.
                               allowed_paths=[str(data_dir() / "exports"), str(attachments_dir())],
                               favicon_path=str(STATIC_DIR / "favicon.png"))


class UIServer:
    """The dashboard, served by a ``DashboardServer`` (one that may already show the starting page)."""

    def __init__(self, ctrl: AppController, server: DashboardServer | None = None):
        self.ctrl = ctrl
        self._front = server
        self._demo: gr.Blocks | None = None

    @property
    def port(self) -> int | None:
        return self._front.port if self._front is not None else None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    def _end_gradio_streams(self) -> None:
        """Let Gradio end its long-lived event streams, so the server can stop without cancelling them."""
        demo = self._demo
        if demo is None:
            return
        try:
            demo._queue.close()
            demo.is_running = False
            if getattr(demo, "app", None) is not None:
                demo.app.stop_event.set()
        except AttributeError as exc:  # Gradio internals moved; the graceful timeout still applies
            log.debug("Could not close Gradio streams: %s", exc)

    async def start(self, port: int | None = None) -> str:
        if self._front is None:
            s = self.ctrl.settings
            self._front = DashboardServer(s.ui_host, s.ui_port)
            await self._front.open(port)
        self._demo = build_ui(self.ctrl)
        await self._front.attach(create_web_app(self.ctrl, self._demo))
        log.info("Dashboard on %s", self.url)
        return self.url

    async def stop(self) -> None:
        self._end_gradio_streams()
        if self._front is not None:
            await self._front.close()
