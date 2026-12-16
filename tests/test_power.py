from colab_bridge.backends.base import BackendError
from colab_bridge.runtime.state import RuntimeState as S
from colab_bridge.win.power import PowerPolicy


async def test_sleep_releases_gpu(make_ctrl):
    ctrl = make_ctrl()
    await ctrl.start_runtime()
    policy = PowerPolicy(ctrl)
    await policy.on_suspend()
    assert ctrl.runtime.handle is None and not policy.release_pending
    assert ctrl.store.sessions()[0]["end_reason"] == "pc sleep"


async def test_sleep_keeps_gpu_when_setting_off(make_ctrl):
    ctrl = make_ctrl(stop_on_sleep=False)
    await ctrl.start_runtime()
    await PowerPolicy(ctrl).on_suspend()
    assert ctrl.runtime.ready


async def test_failed_release_before_sleep_is_retried_on_wake(make_ctrl):
    ctrl = make_ctrl()
    await ctrl.start_runtime()
    real_release = ctrl.backend.release
    calls = []

    async def flaky(handle):
        calls.append(1)
        if len(calls) <= 2:
            raise BackendError("network is down")
        await real_release(handle)

    ctrl.backend.release = flaky
    policy = PowerPolicy(ctrl, resume_delay_s=0)
    await policy.on_suspend()
    assert policy.release_pending and ctrl.runtime.handle is not None
    sub = ctrl.bus.subscribe("toast")
    await policy.on_resume()
    assert ctrl.runtime.handle is None and not policy.release_pending and len(calls) == 3
    assert "slept" in sub.drain()[0].data["text"]


async def test_resume_without_pending_release_does_nothing(make_ctrl):
    ctrl = make_ctrl(stop_on_sleep=False)
    await ctrl.start_runtime()
    await PowerPolicy(ctrl).on_resume()
    assert ctrl.runtime.ready


async def test_session_end_releases_and_survives_errors(make_ctrl):
    ctrl = make_ctrl()
    await ctrl.start_runtime()
    await PowerPolicy(ctrl).on_session_end("windows shutdown")
    assert ctrl.runtime.state is S.DISCONNECTED
    await ctrl.start_runtime()

    async def broken(handle):
        raise BackendError("offline")

    ctrl.backend.release = broken
    await PowerPolicy(ctrl).on_session_end()  # logs, doesn't raise: Windows is ending the process anyway


async def test_app_exit_survives_failed_release_and_remembers_runtime(make_ctrl):
    ctrl = make_ctrl()
    await ctrl.start_runtime()
    rid = ctrl.runtime.handle.runtime_id

    async def broken(handle):
        raise BackendError("offline")

    ctrl.backend.release = broken
    await ctrl.aclose()  # must not raise
    assert ctrl.runtime.persisted()["runtime_id"] == rid  # next start releases it
