"""The dashboard: Gradio 6 Blocks mounted on FastAPI, served on 127.0.0.1:7860."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import gradio as gr
import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.responses import PlainTextResponse

from .. import APP_TITLE
from ..proxy.security import LOOPBACK_NAMES, host_name
from ..proxy.server import bind_loopback
from . import chat_tab, guide_tab, logs_tab, sidebar, views, wizard
from .theme import CSS, HEAD, STATIC_DIR, STATIC_URL, make_theme

if TYPE_CHECKING:
    from ..controller import AppController

log = logging.getLogger(__name__)
STATUS_SECONDS = 5.0


def build_ui(ctrl: AppController) -> gr.Blocks:
    ui = SimpleNamespace()
    toasts = ctrl.bus.subscribe("toast", "idle.warning", "budget.warning", "proxy.started", "auth.expired")
    page = "setup" if wizard.needs_setup(ctrl) else "chat"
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
                    with gr.Tab("Setup", id="setup") as ui.tab_setup:
                        wizard.build(ctrl, ui)
        ui.timer = gr.Timer(STATUS_SECONDS)
        ui.nav.change(lambda p: gr.Tabs(selected=p), ui.nav, ui.tabs)

        sidebar.wire(ctrl, ui)
        chat_tab.wire(ctrl, ui)
        guide_tab.wire(ctrl, ui)
        logs_tab.wire(ctrl, ui)
        wizard.wire(ctrl, ui)

        async def tick() -> tuple[Any, ...]:
            for ev in toasts.drain():
                _notify(ev.topic, ev.data)
            speed = gr.update(visible=ctrl.runtime.ready)  # Guide: a speed test needs a loaded model
            start, stop, cancel, accel, load = sidebar.button_states(ctrl)
            if await ctrl.refresh_sign_in():  # signed in (or out) since the last look, e.g. with gcloud
                choices, value = await sidebar.accelerator_choices(ctrl)
                accel = {**accel, **gr.update(choices=choices, value=value)}
            return _header(ctrl), start, stop, cancel, accel, load, speed

        live = [ui.header, ui.start_btn, ui.stop_btn, ui.cancel_btn, ui.accel, ui.load_btn, ui.guide_speed]
        ui.timer.tick(tick, None, live, show_progress="hidden")
        for btn in (ui.start_btn, ui.stop_btn, ui.cancel_btn):
            btn.click(tick, None, live, show_progress="hidden")
        demo.load(tick, None, live)
    demo.parts = ui  # type: ignore[attr-defined]  # for tests
    return demo


def _header(ctrl: AppController) -> str:
    return views.header_html(ctrl.snapshot(), auto_start=ctrl.settings.auto_start_on_request)


def _notify(topic: str, data: dict[str, Any]) -> None:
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


def create_web_app(ctrl: AppController, demo: gr.Blocks | None = None) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def loopback_only(request, call_next):  # DNS-rebinding guard, as on the proxy
        if host_name(request.headers.get("host")) not in LOOPBACK_NAMES:
            return PlainTextResponse("Requests must be addressed to localhost", status_code=403)
        return await call_next(request)

    app.mount(STATIC_URL, StaticFiles(directory=STATIC_DIR), name="cb-static")  # bundled fonts
    demo = demo or build_ui(ctrl)
    return gr.mount_gradio_app(app, demo, path="/", theme=make_theme(), css=CSS, head=HEAD, footer_links=[],
                               ssr_mode=False, show_error=True,
                               favicon_path=str(STATIC_DIR / "favicon.png"))


class _EmbeddedServer(uvicorn.Server):
    def capture_signals(self):  # type: ignore[override]
        return contextlib.nullcontext()


class UIServer:
    def __init__(self, ctrl: AppController):
        self.ctrl = ctrl
        self._server: _EmbeddedServer | None = None
        self._task: asyncio.Task[None] | None = None
        self._demo: gr.Blocks | None = None
        self.port: int | None = None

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
        s = self.ctrl.settings
        sock = bind_loopback(s.ui_host, s.ui_port if port is None else port)
        self.port = sock.getsockname()[1]
        self._demo = build_ui(self.ctrl)
        config = uvicorn.Config(create_web_app(self.ctrl, self._demo), log_level="warning", access_log=False,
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
        log.info("Dashboard on %s", self.url)
        return self.url

    async def stop(self) -> None:
        self._end_gradio_streams()
        if self._server is not None:
            # A browser tab keeps one Gradio event stream open; uvicorn cancels it after the grace period
            # and would log that as an error. We're exiting (the GPU is already released): don't alarm.
            logging.getLogger("uvicorn.error").setLevel(logging.CRITICAL)
            self._server.should_exit = True
        if self._task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        self._server = self._task = None
