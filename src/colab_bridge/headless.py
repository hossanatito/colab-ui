"""Run the bridge without the dashboard: local API + protections only.

This is the Phase 2 integration checkpoint, and stays useful afterwards for
servers and debugging: ``uv run colab-bridge --headless [--backend local]``.
Ctrl+C releases the GPU before exiting.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal

from .config import Settings
from .controller import AppController
from .proxy.server import ProxyServer
from .win.single_instance import AlreadyRunning, SingleInstance

log = logging.getLogger(__name__)


async def release_crashed_runtime(ctrl: AppController) -> None:
    """A runtime recorded by a previous run that didn't shut down cleanly is ours: release it.

    Other runtimes on the account (e.g. a notebook open in the browser) are only reported.
    """
    record = ctrl.runtime.persisted()
    try:
        live = await ctrl.runtime.find_orphans()
    except Exception as exc:
        log.warning("Could not list existing runtimes: %s", exc)
        return
    if record and record.get("runtime_id") in live:
        rid = record["runtime_id"]
        log.warning("Releasing runtime %s left running by a previous session", rid)
        await ctrl.runtime.release_orphans([rid])
        live.remove(rid)
    elif record:
        ctrl.runtime.forget_persisted()  # already gone; just drop the stale record
    for rid in live:
        log.warning("Another runtime is active on this account (%s). It is still using compute units; "
                    "it was not started by this app, so it is left alone.", rid)


async def run_headless(settings: Settings, *, start_gpu: bool = False) -> None:
    ctrl = AppController(settings)
    proxy = ProxyServer(ctrl)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):  # Windows: no add_signal_handler
            loop.add_signal_handler(sig, stop.set)
    try:
        await release_crashed_runtime(ctrl)
        await ctrl.start()
        url = await proxy.start()
        print(f"Local API:  {url}        (OpenAI-compatible: {url}/v1)")
        if settings.require_api_key:
            print(f"API key:    {ctrl.api_key}")
        else:
            print("API key:    not required (turned off in settings)")
        if proxy.conflict:
            print(f"Note:       {proxy.conflict}")
        print(f"Backend:    {settings.backend}; auto-start on request is "
              f"{'on' if settings.auto_start_on_request else 'off'}; idle timeout "
              f"{settings.idle_timeout_minutes or 'off'} min.  Ctrl+C releases the GPU and exits.")
        if start_gpu:
            await ctrl.start_runtime()
        await stop.wait()
    finally:
        print("Shutting down: releasing the GPU...")
        await proxy.stop()
        await ctrl.aclose()


def main(settings: Settings, *, start_gpu: bool = False) -> int:
    lock = SingleInstance()
    try:
        lock.acquire({"mode": "headless"})
    except AlreadyRunning as exc:
        print(f"Colab-Ollama Bridge is already running (pid {exc.info.get('pid', '?')}).")
        return 1
    try:
        asyncio.run(run_headless(settings, start_gpu=start_gpu))
    except KeyboardInterrupt:
        pass  # Windows: Ctrl+C arrives as KeyboardInterrupt; run_headless's finally already cleaned up
    finally:
        lock.release()
    return 0
