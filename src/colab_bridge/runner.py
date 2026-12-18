"""Run the app: local API, protections and (unless headless) the dashboard.

``uv run gc-labs`` opens the dashboard; ``--headless`` runs only the
local API. Either way Ctrl+C (or closing the console) releases the GPU first.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import logging
import signal
import webbrowser

from .backends.base import BackendError
from .backends.fake import FakeBackend
from .config import Settings
from .controller import AppController
from .proxy.server import ProxyServer
from .win.single_instance import AlreadyRunning, SingleInstance

log = logging.getLogger(__name__)


async def release_crashed_runtime(ctrl: AppController) -> None:
    """A runtime recorded by a previous run that didn't shut down cleanly is ours: release it.

    Other runtimes on the account (e.g. a notebook open in the browser) are only reported. A
    failure here (offline, signed out) never stops the app from starting: the record stays on
    disk for the next start, and the VM's dead-man's switch is the backstop meanwhile.
    """
    try:
        _released, others = await ctrl.runtime.release_recorded()
    except Exception as exc:
        log.warning("Could not check for runtimes left by a previous session: %s", exc)
        if ctrl.runtime.recorded_ids():
            ctrl.bus.publish("toast", level="warning",
                             text="A GPU runtime from the last session may still be running and couldn't be "
                                  "checked. It will be released at the next start, or shuts itself down.")
        return
    _warn_about(others)


async def report_other_runtimes(ctrl: AppController) -> None:
    """With nothing recorded there's nothing to release; runtimes on the account are only reported.

    Runs in the background, so it never delays start-up. It never releases anything: by the time it
    hears back, a GPU this app is starting may be on the account too.
    """
    try:
        live = await ctrl.runtime.find_orphans()
    except Exception as exc:
        log.debug("Could not list the account's runtimes: %s", exc)
        return
    _warn_about([r for r in live if r not in ctrl.runtime.recorded_ids()])


def _warn_about(others: list[str]) -> None:
    for rid in others:
        log.warning("Another runtime is active on this account (%s). It is still using compute units; "
                    "it was not started by this app, so it is left alone.", rid)


async def run(settings: Settings, *, ui: bool = True, start_gpu: bool = False,
              open_browser: bool | None = None, tray: bool = True) -> None:
    from .win.lifecycle import start_lifecycle
    from .win.power import PowerPolicy

    ctrl = AppController(settings)
    proxy = ProxyServer(ctrl)
    front = dashboard = tray_icon = lifecycle = ui_module = others_check = None
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):  # Windows: no add_signal_handler
            loop.add_signal_handler(sig, stop.set)

    def stage(text: str) -> None:
        if front is not None:
            front.set_stage(text)

    try:
        ui_url = None
        if ui:
            # Something to look at straight away: the dashboard's port answers with a starting page that
            # turns into the dashboard when it's ready. Gradio takes seconds to import (far longer on a
            # cold Windows start), so it loads in the background while the app checks Colab.
            from .ui.server import DashboardServer

            front = DashboardServer(settings.ui_host, settings.ui_port)
            ui_url = await front.open()
            ui_module = asyncio.ensure_future(asyncio.to_thread(importlib.import_module, "colab_bridge.ui.app"))
            if settings.open_browser_on_start if open_browser is None else open_browser:
                webbrowser.open(ui_url)
        if tray:
            from .win.tray import start_tray

            tray_icon = start_tray(ctrl, loop, dashboard_url=ui_url, on_quit=stop.set)
        if ctrl.runtime.recorded_ids():  # a previous run didn't shut down cleanly: release its GPU first
            stage("Checking Colab for a GPU left running")
            await release_crashed_runtime(ctrl)
        else:
            others_check = asyncio.ensure_future(report_other_runtimes(ctrl))
        await ctrl.start()
        stage("Starting the local API")
        url = await proxy.start()
        ctrl.proxy_url, ctrl.proxy_note = url, proxy.conflict
        lifecycle = start_lifecycle(loop, PowerPolicy(ctrl), stop.set)
        if front is not None and ui_module is not None:
            stage("Loading the dashboard")
            dashboard = (await ui_module).UIServer(ctrl, front)
            await dashboard.start()
            print(f"Dashboard:  {ui_url}")
        print(f"Local API:  {url}        (OpenAI-compatible: {url}/v1)")
        if settings.require_api_key:
            print(f"API key:    {ctrl.api_key}")
        else:
            print("API key:    not required (turned off in settings)")
        if proxy.conflict:
            print(f"Note:       {proxy.conflict}")
        backend = "simulated GPU" if isinstance(ctrl.backend, FakeBackend) else settings.backend
        print(f"Backend:    {backend}; auto-start on request is "
              f"{'on' if settings.auto_start_on_request else 'off'}; idle timeout "
              f"{settings.idle_timeout_minutes or 'off'} min.  Ctrl+C releases the GPU and exits.")
        if start_gpu:
            try:  # in the background, so Stop / sleep / Ctrl+C can cancel it like a dashboard start
                ctrl.launch_start()
            except BackendError as exc:  # over budget: report it and keep serving
                print(f"GPU:        not started: {exc}")
        await stop.wait()
    finally:
        print("Shutting down: releasing the GPU...")
        if others_check is not None:
            others_check.cancel()
        await ctrl.aclose()  # GPU first: it's the part that costs money
        if tray_icon is not None:
            tray_icon.stop()
        if lifecycle is not None:
            lifecycle.stop()
        if dashboard is not None:
            await dashboard.stop()
        elif front is not None:  # stopped before the dashboard was up
            await front.close()
        if ui_module is not None and not ui_module.done():
            ui_module.add_done_callback(lambda t: t.cancelled() or t.exception())  # an import can't be cancelled
        await proxy.stop()


def main(settings: Settings, *, ui: bool = True, start_gpu: bool = False, open_browser: bool | None = None,
         tray: bool = True) -> int:
    lock = SingleInstance()
    try:
        lock.acquire({"mode": "dashboard" if ui else "headless", "ui_port": settings.ui_port})
    except AlreadyRunning as exc:
        print(f"GC-Labs is already running (pid {exc.info.get('pid', '?')}).")
        if ui and exc.info.get("ui_port"):
            webbrowser.open(f"http://127.0.0.1:{exc.info['ui_port']}/")
        return 1
    try:
        asyncio.run(run(settings, ui=ui, start_gpu=start_gpu, open_browser=open_browser, tray=tray))
    except KeyboardInterrupt:
        pass  # Windows: Ctrl+C arrives as KeyboardInterrupt; run()'s finally already cleaned up
    finally:
        lock.release()
    return 0
