import asyncio

import pytest

from colab_bridge.backends.base import AuthExpired, BackendError, CapacityUnavailable, RuntimeGone
from colab_bridge.backends.fake import FakeBackend
from colab_bridge.events import EventBus
from colab_bridge.runtime.manager import OLLAMA_ENV, RetryPolicy, RuntimeManager, StartCancelled
from colab_bridge.runtime.state import RuntimeState as S

FAST = RetryPolicy(delays=(0.01, 0.01), then=None)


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
    mgr, bus = make(backend, tmp_path, retry=RetryPolicy(delays=(0.01, 0.01, 0.01), then=None))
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


async def test_a_pull_that_goes_silent_ends_with_an_error(tmp_path, monkeypatch):
    """A dead tunnel mid-download used to leave the GPU "Pulling" (and billed) for good."""
    monkeypatch.setattr("colab_bridge.runtime.manager.PULL_SILENCE_S", 0.2)
    mgr, _ = make(FakeBackend(token_delay=1.0), tmp_path)
    await mgr.start("L4")
    with pytest.raises(BackendError, match="stalled"):
        async for _ in mgr.pull("qwen3:8b"):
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

    # A runtime left behind by a "previous run" shows up as an orphan.
    other_mgr, _ = make(backend, tmp_path / "x")
    (tmp_path / "x").mkdir()
    await other_mgr.start("T4")
    orphans = await mgr.find_orphans()
    assert orphans == [other_mgr.handle.runtime_id]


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


async def test_stop_cancels_a_start_still_provisioning(tmp_path):
    """Stop (or sleep, or shutdown) must not wait behind a slow create for the lock."""
    mgr, _ = make(FakeBackend(delay=30), tmp_path)
    start = asyncio.create_task(mgr.start("L4"))
    while mgr.state != S.PROVISIONING:  # noqa: ASYNC110 (polling a test double is fine)
        await asyncio.sleep(0)
    await asyncio.wait_for(mgr.stop("user"), 2)
    assert mgr.state == S.DISCONNECTED and mgr.handle is None
    with pytest.raises(asyncio.CancelledError):
        await start
    assert mgr.recorded_ids() == ["fake-1"]  # kept until a start-up sees it gone


async def test_the_runtime_is_recorded_before_it_is_requested(tmp_path):
    mgr, _ = make(FakeBackend(delay=0.2), tmp_path)
    start = asyncio.create_task(mgr.start("L4"))
    while mgr.persisted() is None:  # noqa: ASYNC110
        await asyncio.sleep(0.01)
    assert mgr.persisted()["phase"] == "provisioning" and mgr.handle is None  # a crash now still leaves a record
    await start
    record = mgr.persisted()
    assert record["runtime_id"] == mgr.handle.runtime_id and record["phase"] == "running"


async def test_release_recorded_deletes_leftovers_and_reports_others(tmp_path):
    backend = FakeBackend()
    (tmp_path / "other").mkdir()
    other, _ = make(backend, tmp_path / "other")
    foreign = await other.start("T4")
    mgr, _ = make(backend, tmp_path)
    h = await mgr.start("L4")
    mgr._write_record("fake-99", phase="provisioning")  # a later failed start
    mgr.handle = None  # the process "crashed"
    released, others = await mgr.release_recorded()
    assert released == [h.runtime_id] and others == [foreign.runtime_id]
    assert mgr.persisted() is None and await backend.list_runtimes() == [foreign.runtime_id]


async def test_a_record_from_another_backend_is_kept(tmp_path):
    mgr, _ = make(FakeBackend(), tmp_path)
    mgr.state_file.write_text('{"runtime_id": "gc-labs-1", "backend": "colab"}')
    assert await mgr.release_recorded() == ([], [])
    assert mgr.recorded_ids() == ["gc-labs-1"]


async def test_a_failed_start_after_a_reclaim_reports_the_error(tmp_path):
    backend = FakeBackend()
    mgr, _ = make(backend, tmp_path)
    await mgr.start("L4")
    mgr.mark_reclaimed()
    backend.eligible = ()
    with pytest.raises(BackendError):
        await mgr.start("L4")
    assert mgr.state == S.ERROR  # was an InvalidTransition from Reclaimed


async def test_keeps_trying_until_the_wait_limit(tmp_path):
    backend = FakeBackend(eligible=("L4",), full_tiers={"L4": 99})
    mgr, bus = make(backend, tmp_path, retry=RetryPolicy(delays=(), then=0.02, max_wait_s=0.15))
    with bus.subscribe("state") as sub, pytest.raises(CapacityUnavailable, match="No GPU free"):
        await mgr.start("auto", preference=["L4"])
    queued = [e.data["detail"] for e in sub.drain() if e.data["new"] == S.QUEUED]
    assert len(queued) >= 4 and "of 0:00" in queued[0]  # many rounds, each saying how long it has waited
    assert len(backend.provision_attempts) == len(queued) + 1
    assert mgr.state == S.ERROR


async def test_no_wait_limit_keeps_going_until_cancelled(tmp_path):
    backend = FakeBackend(eligible=("L4",), full_tiers={"L4": 99})
    mgr, bus = make(backend, tmp_path, retry=RetryPolicy.for_minutes(0))
    mgr.retry.delays, mgr.retry.then = (), 0.01
    task = asyncio.create_task(mgr.start("L4"))
    while len(backend.provision_attempts) < 20:  # noqa: ASYNC110
        await asyncio.sleep(0.01)
    assert "Stop waiting" in mgr.sm.detail
    mgr.cancel_start()
    with pytest.raises(StartCancelled):
        await task


def test_policy_for_the_setting():
    assert RetryPolicy.for_minutes(30).max_wait_s == 1800
    assert RetryPolicy.for_minutes(0).max_wait_s is None
    p = RetryPolicy(delays=(5,), then=None)
    assert p.delay(0) == 5 and p.delay(1) is None


async def test_auto_skips_tiers_over_the_hourly_limit(tmp_path):
    backend = FakeBackend()
    mgr, _ = make(backend, tmp_path)
    handle = await mgr.start("auto", preference=["H100", "A100", "L4"], skip={"H100", "A100"})
    assert handle.accelerator == "L4" and backend.provision_attempts == ["L4"]
    await mgr.stop()


async def test_auto_with_every_tier_over_the_limit(tmp_path):
    mgr, _ = make(FakeBackend(eligible=("H100",)), tmp_path)
    with pytest.raises(BackendError, match="limit"):
        await mgr.start("auto", preference=["H100"], skip={"H100"}, skip_reason="over your limit")
    assert mgr.state == S.ERROR


async def test_a_cached_model_is_copied_from_drive_not_downloaded(tmp_path):
    backend = FakeBackend(drive_cache={"gemma4:26b": 17_000_000_000})
    mgr, bus = make(backend, tmp_path)
    with bus.subscribe("state") as sub:
        await mgr.start("L4", model="gemma4:26b")
        details = [e.data["detail"] for e in sub.drain()]
    fake = backend.server(mgr.handle).fake
    assert mgr.model == "gemma4:26b" and mgr.state == S.READY
    assert ("POST", "/api/pull") not in fake.requests  # nothing from the registry
    assert "Copying gemma4:26b from Drive: 50%" in details
    assert backend.saved == []
    await mgr.stop()


async def test_a_new_download_is_saved_to_drive_in_the_background(tmp_path):
    backend = FakeBackend(drive_cache={})
    mgr, bus = make(backend, tmp_path)
    with bus.subscribe("toast") as sub:
        await mgr.start("L4", model="gemma4:26b")
        assert ("POST", "/api/pull") in backend.server(mgr.handle).fake.requests
        for _ in range(100):
            if backend.saved:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.01)
        texts = [e.data["text"] for e in sub.drain()]
    assert backend.saved == ["gemma4:26b"] and any("Saved gemma4:26b to your Drive" in t for t in texts)
    await mgr.stop()


async def test_a_model_already_on_the_machine_isnt_copied_or_saved(tmp_path):
    backend = FakeBackend(preinstalled_models=("qwen3:8b",), drive_cache={"qwen3:8b": 5})
    mgr, _ = make(backend, tmp_path)
    await mgr.start("L4", model="qwen3:8b")
    await asyncio.sleep(0.05)
    assert ("POST", "/api/pull") in backend.server(mgr.handle).fake.requests and backend.saved == []
    await mgr.stop()


async def test_a_failing_cache_falls_back_to_the_registry(tmp_path):
    backend = FakeBackend(drive_cache={"gemma4:26b": 5})

    async def broken(handle, model):
        raise RuntimeError("Drive is down")
        yield  # pragma: no cover

    backend.restore_model = broken
    mgr, _ = make(backend, tmp_path)
    await mgr.start("L4", model="gemma4:26b")
    assert mgr.model == "gemma4:26b" and ("POST", "/api/pull") in backend.server(mgr.handle).fake.requests
    await mgr.stop()


async def test_model_is_loaded_with_the_chosen_context(tmp_path):
    backend = FakeBackend()
    mgr, bus = make(backend, tmp_path)
    with bus.subscribe("state") as sub:
        handle = await mgr.start("L4", model="qwen3:8b", num_ctx=32768)
        details = [e.data.get("detail", "") for e in sub.drain()]
    assert backend.server(handle).fake.loaded_ctx == 32768 and mgr.num_ctx == 32768
    assert "Warming up qwen3:8b with a 32k context" in details
    # Loading it again at another length reloads it at that length
    async for _ in mgr.pull("qwen3:8b", num_ctx=8192):
        pass
    assert backend.server(handle).fake.loaded_ctx == 8192 and mgr.num_ctx == 8192
    await mgr.stop()
    assert mgr.num_ctx is None


async def test_stop_keeps_and_sweeps_runtimes_left_by_an_earlier_start(tmp_path):
    """A create that timed out may still finish on Colab's side: its ID mustn't be forgotten at Stop."""
    backend = FakeBackend()
    mgr, _ = make(backend, tmp_path)
    stray = await backend.provision("L4", {}, lambda *_: None)  # created, then "lost" by a start that timed out
    mgr._write_record(stray.runtime_id, phase="provisioning")
    h = await mgr.start("L4")
    assert set(mgr.recorded_ids()) == {stray.runtime_id, h.runtime_id}

    backend.fail_list = True  # offline at Stop: the record must keep the stray for the next start-up
    await mgr.stop("user")
    await asyncio.gather(*mgr._background)
    assert mgr.recorded_ids() == [stray.runtime_id] and stray.runtime_id in backend._servers

    backend.fail_list = False
    released, _ = await mgr.release_recorded()  # the next start-up
    assert released == [stray.runtime_id] and mgr.persisted() is None


async def test_stop_sweeps_the_leftovers_in_the_background(tmp_path):
    backend = FakeBackend()
    mgr, _ = make(backend, tmp_path)
    stray = await backend.provision("L4", {}, lambda *_: None)
    mgr._write_record(stray.runtime_id, phase="provisioning")
    await mgr.start("L4")
    await mgr.stop("user")
    await asyncio.gather(*mgr._background)
    assert await backend.list_runtimes() == [] and mgr.persisted() is None


async def test_stop_also_cancels_a_start_waiting_behind_another(tmp_path):
    """Start from the dashboard, a request wakes the GPU meanwhile, then Stop: no new GPU may follow."""
    backend = FakeBackend(delay=0.5)
    mgr, _ = make(backend, tmp_path)
    first = asyncio.create_task(mgr.start("L4"))
    while mgr.state != S.PROVISIONING:  # noqa: ASYNC110
        await asyncio.sleep(0)
    second = asyncio.create_task(mgr.start("L4"))  # waits for the lock
    await asyncio.sleep(0.01)
    await asyncio.wait_for(mgr.stop("user"), 2)
    results = await asyncio.gather(first, second, return_exceptions=True)
    assert isinstance(results[0], asyncio.CancelledError) and isinstance(results[1], StartCancelled)
    assert backend.provision_attempts == ["L4"] and mgr.handle is None and mgr.state == S.DISCONNECTED
