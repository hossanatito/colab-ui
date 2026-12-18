import asyncio

import pytest

from colab_bridge.backends.base import Balance
from colab_bridge.backends.fake import FakeBackend
from colab_bridge.controller import BudgetRefused
from colab_bridge.guardians import Guardians
from colab_bridge.guardians.activity import ActivityTracker
from colab_bridge.runtime.state import RuntimeState as S


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


def topics(sub):
    return [e.topic for e in sub.drain()]


def test_activity_tracker():
    clock = Clock()
    a = ActivityTracker(clock)
    clock.advance(30)
    assert a.idle_seconds() == 30
    with a.active():
        clock.advance(500)
        assert a.idle_seconds() == 0  # never idle while a request streams
    assert a.idle_seconds() == 0 and a.in_flight == 0
    clock.advance(5)
    assert a.idle_seconds() == 5


async def test_idle_warns_then_stops_and_new_activity_cancels(make_ctrl):
    clock = Clock()
    ctrl = make_ctrl(activity=ActivityTracker(clock), idle_timeout_minutes=15)
    await ctrl.start_runtime()
    sub = ctrl.bus.subscribe("idle.warning", "idle.cancelled", "idle.stop")

    clock.advance(14 * 60 + 10)
    await ctrl.idle.tick()
    assert topics(sub) == ["idle.warning"]
    ctrl.activity.touch()  # a request arrives
    await ctrl.idle.tick()
    assert topics(sub) == ["idle.cancelled"]

    ctrl.activity.begin()  # long generation in flight, streaming as it goes
    for _ in range(12):
        clock.advance(5 * 60)
        ctrl.activity.touch()
        await ctrl.idle.tick()
    assert ctrl.runtime.ready
    ctrl.activity.end()
    clock.advance(15 * 60)
    await ctrl.idle.tick()
    assert "idle.stop" in topics(sub)
    assert ctrl.runtime.state is S.DISCONNECTED and ctrl.idle.seconds_since_stop() is not None
    assert ctrl.store.sessions()[0]["end_reason"] == "idle"


async def test_idle_disabled(make_ctrl):
    clock = Clock()
    ctrl = make_ctrl(activity=ActivityTracker(clock), idle_timeout_minutes=0)
    await ctrl.start_runtime()
    clock.advance(10 ** 6)
    await ctrl.idle.tick()
    assert ctrl.runtime.ready


async def test_balance_floor_refuses_start(make_ctrl):
    ctrl = make_ctrl(backend=FakeBackend(start_balance=3.0, preinstalled_models=("qwen3:8b",)))
    await ctrl.balance_monitor.tick()
    assert ctrl.balance.units == pytest.approx(3.0)
    with pytest.raises(BudgetRefused, match="below your minimum"):
        await ctrl.start_runtime()
    assert ctrl.runtime.handle is None
    ctrl.settings.min_balance_units = 0
    await ctrl.start_runtime()
    assert ctrl.runtime.ready


async def test_session_cap_warns_then_stops(make_ctrl):
    ctrl = make_ctrl(session_unit_cap=1.0)
    clock = Clock()
    ctrl.budget.clock = clock
    await ctrl.start_runtime("L4")  # fake L4 burns 3 units/hr
    ctrl.budget.started_at = clock()  # session clock starts now (normally the runtime's creation time)
    ctrl.balance = Balance(None, 3.0, estimated=True)
    sub = ctrl.bus.subscribe("budget.warning", "budget.stop")
    clock.advance(0.31 * 3600)  # 0.93 units
    await ctrl.budget.tick()
    await ctrl.budget.tick()
    assert topics(sub) == ["budget.warning"]
    clock.advance(0.05 * 3600)  # 1.08 units
    await ctrl.budget.tick()
    assert topics(sub) == ["budget.stop"]
    assert ctrl.runtime.handle is None
    s = ctrl.store.sessions()[0]
    assert s["end_reason"] == "session unit cap" and s["units_used"] == pytest.approx(1.08, abs=0.01)


async def test_session_cap_counts_from_the_gpu_not_from_ready(make_ctrl):
    """A long download is billed too: the session (and its cap) must start before the pull."""
    ctrl = make_ctrl()
    seen = []

    async def pull(model, *, num_ctx=None):
        seen.append(ctrl.budget.started_at)
        yield {"status": "success"}

    ctrl.runtime.pull = pull
    await ctrl.start_runtime("L4", model="qwen3:8b")
    assert seen and seen[0] is not None
    assert len(ctrl.store.sessions()) == 1  # started once, not again when the start finished


async def test_session_units_prefer_live_balance(make_ctrl):
    ctrl = make_ctrl()
    ctrl.balance = Balance(100.0, 3.0, estimated=False)
    await ctrl.start_runtime("L4")
    ctrl.balance = Balance(97.5, 3.0, estimated=False)
    assert ctrl.budget.session_units() == (2.5, False)


async def test_heartbeat_collects_metrics_and_detects_reclaim(make_ctrl):
    backend = FakeBackend(preinstalled_models=("qwen3:8b",))
    ctrl = make_ctrl(backend=backend)
    await ctrl.start_runtime("T4")
    await ctrl.heartbeat.tick()
    assert ctrl.metrics.gpu_name == "Tesla T4" and backend.heartbeats == 1
    backend.simulate_reclaim(ctrl.runtime.handle)
    await ctrl.heartbeat.tick()
    assert ctrl.runtime.state is S.RECLAIMED and ctrl.runtime.handle is None
    assert ctrl.store.sessions()[0]["end_reason"] == "reclaimed"


async def test_heartbeat_does_nothing_without_runtime(make_ctrl):
    backend = FakeBackend()
    ctrl = make_ctrl(backend=backend)
    await ctrl.heartbeat.tick()
    assert backend.heartbeats == 0


async def test_balance_monitor_signed_out(make_ctrl):
    ctrl = make_ctrl(backend=FakeBackend(auth_ok=False))

    async def boom():
        from colab_bridge.backends.base import AuthExpired
        raise AuthExpired("token revoked")

    ctrl.backend.balance = boom
    sub = ctrl.bus.subscribe("auth.expired")
    await ctrl.balance_monitor.tick()
    await ctrl.balance_monitor.tick()
    assert topics(sub) == ["auth.expired"]  # once, not every minute
    assert ctrl.balance.estimated


async def test_guardians_runner_survives_errors(make_ctrl):
    ctrl = make_ctrl()
    calls = []

    async def flaky():
        calls.append(1)
        raise RuntimeError("boom")

    ctrl.idle.tick = flaky
    g = Guardians(ctrl, intervals={"idle": 0.01, "heartbeat": 10, "budget": 10, "balance": 10})
    g.start()
    await asyncio.sleep(0.1)
    await g.stop()
    assert len(calls) >= 3


def test_a_stalled_request_stops_holding_the_gpu_awake():
    from colab_bridge.guardians.activity import STALL_SECONDS, ActivityTracker
    now = [0.0]
    a = ActivityTracker(clock=lambda: now[0])
    a.begin()
    now[0] = STALL_SECONDS - 1
    assert a.idle_seconds() == 0.0  # in flight and recent: busy
    now[0] = STALL_SECONDS + 60
    assert a.idle_seconds() == STALL_SECONDS + 60  # a client that stopped reading no longer counts


async def test_auto_hourly_limit_leaves_out_dear_gpus(make_ctrl):
    backend = FakeBackend()
    ctrl = make_ctrl(backend=backend, auto_max_units_per_hour=5, auto_preference=["H100", "A100", "G4", "L4"])
    skip, _ = ctrl.over_rate_limit()
    assert {"H100", "A100", "G4"} <= skip and "L4" not in skip and "T4" not in skip
    await ctrl.start_runtime("auto")
    assert ctrl.runtime.handle.accelerator == "L4" and backend.provision_attempts == ["L4"]


async def test_auto_hourly_limit_below_every_gpu(make_ctrl):
    ctrl = make_ctrl(auto_max_units_per_hour=1)
    with pytest.raises(Exception, match="Auto limit of 1 units"):
        await ctrl.start_runtime("auto")
    assert ctrl.runtime.handle is None


async def test_start_uses_the_wait_setting(make_ctrl):
    ctrl = make_ctrl(queue_wait_minutes=45)
    await ctrl.start_runtime()
    assert ctrl.runtime.retry.max_wait_s == 45 * 60
