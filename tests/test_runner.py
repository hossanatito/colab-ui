import asyncio
import socket

import uvicorn
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route

from colab_bridge.backends.fake import FakeBackend
from colab_bridge.runner import release_crashed_runtime, wait_healthy


async def test_runtime_left_by_a_crash_is_released_others_left_alone(make_ctrl):
    backend = FakeBackend(preinstalled_models=("qwen3:8b",))
    foreign = make_ctrl(backend=backend)  # e.g. a notebook the user has open in the browser
    await foreign.start_runtime()
    foreign.runtime.state_file.unlink()  # not recorded on disk by us
    crashed = make_ctrl(backend=backend)
    await crashed.start_runtime()
    ours = crashed.runtime.handle.runtime_id

    crashed.runtime.handle = None  # the old process died without releasing
    restarted = make_ctrl(backend=backend)
    assert restarted.runtime.persisted()["runtime_id"] == ours
    await release_crashed_runtime(restarted)
    assert await backend.list_runtimes() == [foreign.runtime.handle.runtime_id]
    assert restarted.runtime.persisted() is None


async def test_stale_record_is_forgotten(make_ctrl):
    backend = FakeBackend(preinstalled_models=("qwen3:8b",))
    ctrl = make_ctrl(backend=backend)
    await ctrl.start_runtime()
    backend.simulate_reclaim(ctrl.runtime.handle)
    ctrl.runtime.handle = None
    fresh = make_ctrl(backend=backend)
    await release_crashed_runtime(fresh)
    assert fresh.runtime.persisted() is None


async def test_wait_healthy_waits_for_every_url():
    async def ok(request):
        return PlainTextResponse("ok")

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    url = f"http://127.0.0.1:{port}/"
    assert not await wait_healthy(url, wait_s=0.5)  # nothing listening yet

    server = uvicorn.Server(uvicorn.Config(Starlette(routes=[Route("/", ok)]), port=port,
                                           log_config=None, lifespan="off"))
    task = asyncio.create_task(server.serve())
    try:
        assert await wait_healthy(url, url, wait_s=10)
    finally:
        server.should_exit = True
        await task


def test_missing_colab_backend_falls_back_to_simulated_gpu(monkeypatch):
    import builtins

    from colab_bridge.backends.fake import FakeBackend
    from colab_bridge.config import BackendKind, Settings
    from colab_bridge.controller import make_backend

    # A broken install (fastcolab missing) must still launch, on the simulated GPU, rather than crash.
    real_import = builtins.__import__

    def fail_colab(name, globals=None, locals=None, fromlist=(), level=0):
        if name.endswith("backends.colab") or (level and "colab" in (fromlist or ()) and name == "backends"):
            raise ImportError("No module named 'fastcolab'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fail_colab)
    assert isinstance(make_backend(Settings(backend=BackendKind.COLAB)), FakeBackend)
