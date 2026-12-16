import asyncio

import pytest

from colab_bridge.backends.base import AuthExpired, BackendError, CapacityUnavailable, RuntimeGone
from colab_bridge.backends.fake import FakeBackend
from colab_bridge.events import EventBus
from colab_bridge.runtime.manager import OLLAMA_ENV, RetryPolicy, RuntimeManager, StartCancelled
from colab_bridge.runtime.state import RuntimeState as S

FAST = RetryPolicy(delays=(0.01, 0.01))


def make(backend=None, tmp_path=None, retry=FAST):
    bus = EventBus()
    mgr = RuntimeManager(backend or FakeBackend(), bus, state_file=tmp_path / "active.json", retry=retry)
    return mgr, bus


async def test_start_pull_ready_stop(tmp_path):
    backend = FakeBackend()
    mgr, bus = make(backend, tmp_path)
    with bus.subscribe("state") as sub:
        handle = await mgr.start("L4", model="qwen3:8b")
        assert mgr.ready and mgr.model == "qwen3:8b"
        assert handle.extra["env"] == OLLAMA_ENV
        assert mgr.persisted()["runtime_id"] == handle.runtime_id
        await mgr.stop()
        states = [e.data["new"] for e in sub.drain()]
    # The second PULLING is the warm-up ("Warming up qwen3:8b").
    assert states == [S.PROVISIONING, S.INSTALLING, S.PULLING, S.PULLING, S.READY, S.STOPPING, S.DISCONNECTED]
    assert mgr.persisted() is None
    assert await backend.list_runtimes() == []


async def test_start_is_idempotent(tmp_path):
    mgr, _ = make(tmp_path=tmp_path)
    h1 = await mgr.start("L4")
    h2 = await mgr.start("L4")
    assert h1 is h2 and mgr.state == S.READY
    await mgr.stop()


async def test_auto_prefers_order_and_skips_full_tier(tmp_path):
    backend = FakeBackend(full_tiers={"L4": 99})
    mgr, _ = make(backend, tmp_path)
    handle = await mgr.start("auto", preference=["L4", "G4", "A100"])
    assert handle.accelerator == "G4"
    assert backend.provision_attempts == ["L4", "G4"]
    await mgr.stop()


async def test_auto_queues_then_succeeds(tmp_path):
    backend = FakeBackend(eligible=("L4",), full_tiers={"L4": 2})
    mgr, bus = make(backend, tmp_path, retry=RetryPolicy(delays=(0.01, 0.01, 0.01)))
    with bus.subscribe("state") as sub:
        await mgr.start("auto", preference=["L4"])
        states = [e.data["new"] for e in sub.drain()]
    assert states.count(S.QUEUED) == 2 and mgr.state == S.READY
    await mgr.stop()


async def test_all_full_gives_error(tmp_path):
    backend = FakeBackend(eligible=("L4",), full_tiers={"L4": 99})
    mgr, _ = make(backend, tmp_path)
    with pytest.raises(CapacityUnavailable):
        await mgr.start("L4")
    assert mgr.state == S.ERROR and mgr.handle is None


async def test_cancel_while_queued(tmp_path):
    backend = FakeBackend(eligible=("L4",), full_tiers={"L4": 99})
    mgr, _ = make(backend, tmp_path, retry=RetryPolicy(delays=(30, 30)))
    task = asyncio.create_task(mgr.start("L4"))
    for _ in range(100):
        if mgr.state == S.QUEUED:
            break
        await asyncio.sleep(0.01)
    mgr.cancel_start()
    with pytest.raises(StartCancelled):
        await task
    assert mgr.state == S.DISCONNECTED


async def test_ineligible_accelerator(tmp_path):
    mgr, _ = make(FakeBackend(eligible=("T4",)), tmp_path)
    with pytest.raises(BackendError, match="not available"):
        await mgr.start("H100")


async def test_auth_expired(tmp_path):
    mgr, _ = make(FakeBackend(auth_ok=False), tmp_path)
    with pytest.raises(AuthExpired):
        await mgr.start("L4")
    assert mgr.state == S.AUTH_EXPIRED


async def test_failed_pull_returns_to_ready(tmp_path):
    mgr, _ = make(tmp_path=tmp_path)
    await mgr.start("L4")
    with pytest.raises(BackendError, match="does not exist"):
        async for _ in mgr.pull("missing:tag"):
            pass
    assert mgr.state == S.READY
    await mgr.stop()


async def test_reclaim_and_orphans(tmp_path):
    backend = FakeBackend()
    mgr, bus = make(backend, tmp_path)
    handle = await mgr.start("L4")
    backend.simulate_reclaim(handle)
    with pytest.raises(RuntimeGone):
        await backend.heartbeat(handle)
    mgr.mark_reclaimed()
    assert mgr.state == S.RECLAIMED and mgr.handle is None and mgr.persisted() is None

    # A runtime left behind by a "previous run" shows up as an orphan and can be released.
    other_mgr, _ = make(backend, tmp_path / "x")
    (tmp_path / "x").mkdir()
    await other_mgr.start("T4")
    orphans = await mgr.find_orphans()
    assert orphans == [other_mgr.handle.runtime_id]
    await mgr.release_orphans(orphans)
    assert await backend.list_runtimes() == []


async def test_balance_decreases_while_running(tmp_path):
    backend = FakeBackend(start_balance=100)
    mgr, _ = make(backend, tmp_path)
    await mgr.start("H100")
    await asyncio.sleep(0.05)
    bal = await backend.balance()
    assert bal.units < 100 and bal.burn_per_hour == 18.0
    await mgr.stop()
    assert (await backend.balance()).burn_per_hour == 0


async def test_signed_out_before_listing_gpus_is_auth_expired(tmp_path):
    backend = FakeBackend()

    async def signed_out():
        raise AuthExpired("Not signed in to Google")

    backend.accelerators = signed_out
    mgr, _ = make(backend, tmp_path)
    with pytest.raises(AuthExpired):
        await mgr.start("auto", preference=["L4"])
    assert mgr.state == S.AUTH_EXPIRED


async def test_unavailable_gpu_type_is_an_error_state(tmp_path):
    mgr, _ = make(FakeBackend(eligible=("T4",)), tmp_path)
    with pytest.raises(BackendError, match="not available"):
        await mgr.start("H100")
    assert mgr.state == S.ERROR
