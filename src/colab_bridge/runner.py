"""Run the app: local API, protections and (unless headless) the dashboard.

``uv run gc-labs`` opens the dashboard; ``--headless`` runs only the
local API. Either way Ctrl+C (or closing the console) releases the GPU first.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import webbrowser

import httpx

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
    for rid in others:
        log.warning("Another runtime is active on this account (%s). It is still using compute units; "
                    "it was not started by this app, so it is left alone.", rid)


async def wait_healthy(*urls: str, wait_s: float = 15.0) -> bool:
    """True once every URL answers (the browser shouldn't open onto an error page)."""
    async with httpx.AsyncClient(timeout=2) as c:
        for _ in range(int(wait_s / 0.25)):
            try:
                codes = [(await c.get(u)).status_code for u in urls]
                if all(code < 500 for code in codes):
                    return True
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.25)
    return False


async def run(settings: Settings, *, ui: bool = True, start_gpu: bool = False,
              open_browser: bool | None = None, tray: bool = True) -> None:
    from .win.lifecycle import start_lifecycle
    from .win.power import PowerPolicy

    ctrl = AppController(settings)
    proxy = ProxyServer(ctrl)
    dashboard = tray_icon = lifecycle = None
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):  # Windows: no add_signal_handler
            loop.add_signal_handler(sig, stop.set)
    try:
        await release_crashed_runtime(ctrl)
        await ctrl.start()
        url = await proxy.start()
        ctrl.proxy_url, ctrl.proxy_note = url, proxy.conflict
        lifecycle = start_lifecycle(loop, PowerPolicy(ctrl), stop.set)
        ui_url = None
        if ui:
            from .ui.app import UIServer

            dashboard = UIServer(ctrl)
            ui_url = await dashboard.start()
            print(f"Dashboard:  {ui_url}")
        if tray:
            from .win.tray import start_tray

            tray_icon = start_tray(ctrl, loop, dashboard_url=ui_url, on_quit=stop.set)
        if ui_url and (settings.open_browser_on_start if open_browser is None else open_browser):
            if await wait_healthy(ui_url, url):
                webbrowser.open(ui_url)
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
        await ctrl.aclose()  # GPU first: it's the part that costs money
        if tray_icon is not None:
            tray_icon.stop()
        if lifecycle is not None:
            lifecycle.stop()
        if dashboard is not None:
            await dashboard.stop()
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
