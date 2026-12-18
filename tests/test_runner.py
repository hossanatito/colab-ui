import logging

from colab_bridge.backends.fake import FakeBackend
from colab_bridge.runner import release_crashed_runtime, report_other_runtimes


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


async def test_with_nothing_recorded_other_runtimes_are_only_reported(make_ctrl, caplog):
    backend = FakeBackend(preinstalled_models=("qwen3:8b",))
    foreign = make_ctrl(backend=backend)
    await foreign.start_runtime()
    foreign.runtime.state_file.unlink()
    fresh = make_ctrl(backend=backend)
    with caplog.at_level(logging.WARNING, logger="colab_bridge.runner"):
        await report_other_runtimes(fresh)
    assert foreign.runtime.handle.runtime_id in caplog.text
    assert await backend.list_runtimes() == [foreign.runtime.handle.runtime_id]  # left alone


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
