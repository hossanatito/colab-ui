"""ColabBackend against stand-ins for fastcolab, the Google credential and the SSH tunnel.

The stand-ins behave like the real services did in the Phase 0 spike: a runtime with a Jupyter
file store, a detached job that writes a log, and a tunnel that ends at an Ollama server (here the
fake one). The real thing is checked on Windows with spikes/colab_spike.py and Phase 5 acceptance.
"""

import asyncio
import itertools
import json
import time

import httpx
import pytest

from colab_bridge.auth.credentials import NarrowToken
from colab_bridge.backends import colab as colab_mod
from colab_bridge.backends.base import AuthExpired, BackendError, CapacityUnavailable, RuntimeGone
from colab_bridge.backends.colab import AGENT_EXIT, AGENT_LOG, REL_DIR, ColabBackend, _classify, _seconds_left
from colab_bridge.backends.fake_ollama import FakeOllama, FakeOllamaServer
from colab_bridge.config import Settings
from colab_bridge.events import EventBus
from colab_bridge.runtime.manager import OLLAMA_ENV, RuntimeManager
from colab_bridge.runtime.state import RuntimeState as S

TOKEN = "narrow-token-value"


def rfc3339(seconds_from_now: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S.123456789Z", time.gmtime(time.time() + seconds_from_now))


class FakeRuntime:
    def __init__(self, colab, rid, agent_log, metrics):
        self.colab, self.id, self.name = colab, rid, f"runtimes/{rid}"
        self.url, self.token, self.expire_time = f"https://{rid}.colab.example", "proxy-1", rfc3339(3600)
        self.files: dict[str, bytes] = {}
        self.agent_log, self.metrics = agent_log, metrics
        self.launches = 0
        self.refreshes = 0
        self.fail_uploads = 0
        self.fail_launch_after_start = False
        self.fail_downloads = False

    async def upload(self, data, path):
        if self.fail_uploads:
            self.fail_uploads -= 1
            raise httpx.ReadTimeout("timed out")
        self.files[path] = data.encode() if isinstance(data, str) else data

    async def download(self, path):
        if self.fail_downloads:
            raise httpx.ConnectError("connection lost")
        if path not in self.files:
            raise FileNotFoundError(path)
        return self.files[path]

    async def launch(self, code, log, exit_file):
        if "def restore(model)" in code:  # the Drive cache job: answer as the colab's script says
            cmd = json.loads(json.loads(code.split("\n", 1)[0].split("=", 1)[1]))["cmd"]
            self.colab.cache_jobs.append((cmd, code))
            self.files[log] = "".join(f"CACHE {x}\n" for x in self.colab.cache_log[cmd]).encode()
            return
        assert "AGENT READY" in code or "READY version=" in code
        self.launches += 1
        self.files[log] = self.agent_log.encode()
        if self.metrics is not None:
            self.files[f"{REL_DIR}/metrics.json"] = json.dumps(self.metrics).encode()
        if self.fail_launch_after_start:
            self.fail_launch_after_start = False
            raise httpx.RemoteProtocolError("connection lost")

    async def refresh(self):
        self.refreshes += 1
        self.token, self.expire_time = f"proxy-{self.refreshes + 1}", rfc3339(3600)


READY_LOG = "AGENT installing\nAGENT installed seconds=33.0\nAGENT READY version=0.40.22\n"
L4_METRICS = {"gpu_name": "NVIDIA L4", "vram_used_mib": 512.0, "vram_total_mib": 23034.0, "gpu_util_pct": 3.0,
              "ram_total_gb": 56.9, "ram_used_gb": 4.2, "loaded": ["qwen3:8b"]}


class FakeColab:
    def __init__(self, agent_log=READY_LOG, metrics=L4_METRICS, start_error=None):
        self.agent_log, self.metrics, self.start_error = agent_log, metrics, start_error
        self.live: dict[str, FakeRuntime] = {}
        self.deleted: list[str] = []
        self.started: list[tuple[str, float]] = []
        self.high_mem: list[bool] = []
        self.cache_jobs: list[tuple[str, str]] = []
        self.cache_log = {"restore": ["MISS this model isn't in the cache yet"], "save": ["DONE saved 1.0 GB"]}

    async def specs(self, eligible_only=True):
        rows = [("T4", "VARIANT_GPU", "SHAPE_STANDARD", True), ("T4", "VARIANT_GPU", "SHAPE_HIGHMEM", True),
                ("L4", "VARIANT_GPU", "SHAPE_STANDARD", True), ("H100", "VARIANT_GPU", "SHAPE_STANDARD", False),
                ("NONE", "VARIANT_CPU", "SHAPE_STANDARD", True), ("V6E1", "VARIANT_TPU", "SHAPE_STANDARD", True)]
        return [{"accelerator": a, "variant": v, "shape": s, "eligible": e} for a, v, s, e in rows]

    async def start(self, hw, high_mem=True, runtime_id=None, timeout=180):  # noqa: ASYNC109 (fastcolab's)
        self.started.append((hw, timeout))
        self.high_mem.append(high_mem)
        if self.start_error:
            raise self.start_error
        rt = FakeRuntime(self, runtime_id or f"rt-{len(self.started)}", self.agent_log, self.metrics)
        self.live[rt.id] = rt
        return rt

    async def runtimes(self):
        return list(self.live.values())

    async def delete(self, name, allow_missing=True):
        rid = name.split("/")[-1]
        self.deleted.append(rid)
        self.live.pop(rid, None)

    async def usage(self):
        class U:
            balance, rate_hourly = 359.6, 4.82
        return U()


class FakeTunnel:
    """Ends at a fake Ollama server instead of SSH-over-WebSocket."""

    instances: list["FakeTunnel"] = []

    def __init__(self, url_and_token, remote_port=11434):
        self.url_and_token = url_and_token
        self.server = FakeOllamaServer(FakeOllama(models=["qwen3:8b"]))
        self.port = None
        self.opened_with: list[tuple[str, str]] = []
        self.ensured = 0
        self.closed = False
        FakeTunnel.instances.append(self)

    async def open(self):
        self.opened_with.append(await self.url_and_token())
        await self.server.start()
        self.port = self.server.port
        return self.port

    async def ensure(self):
        self.ensured += 1
        return self.port

    async def close(self):
        self.closed = True
        await self.server.stop()


class FakeCreds:
    quota_project = "gc-labs-test"

    def __init__(self, error=None):
        self.error = error

    async def get(self):
        if self.error:
            raise self.error
        return object()

    async def narrow_token(self):
        return NarrowToken(TOKEN, time.time(), time.time() + 3600)

    async def drive_token(self):
        if self.error:
            raise self.error
        return NarrowToken("drive-token", time.time(), time.time() + 3600)

    def forget(self):
        pass


@pytest.fixture(autouse=True)
def predictable_runtime_ids(monkeypatch):
    ids = (f"rt-{i}" for i in itertools.count(1))
    monkeypatch.setattr(colab_mod, "new_runtime_id", lambda: next(ids))


async def no_sleep(_):
    return None


def make(colab=None, creds=None, **settings):
    colab = colab or FakeColab()

    async def factory(_creds):
        return colab

    backend = ColabBackend(Settings(**settings), credentials=creds or FakeCreds(), colab_factory=factory,
                           tunnel_factory=FakeTunnel, sleep=no_sleep, poll_s=0)
    return backend, colab


async def provision(backend, accel="L4"):
    seen = []

    async def progress(state, detail):
        seen.append((state, detail))

    handle = await backend.provision(accel, dict(OLLAMA_ENV), progress)
    return handle, seen


# ---------------------------------------------------------------------- start
async def test_provision_starts_agent_and_tunnel():
    backend, colab = make(deadman_minutes=12)
    handle, seen = await provision(backend)
    rt = colab.live["rt-1"]
    assert colab.started == [("l4", 600)]
    assert rt.launches == 1
    assert json.loads(rt.files[f"{REL_DIR}/config.json"]) == {"env": OLLAMA_ENV}
    hb = json.loads(rt.files[f"{REL_DIR}/heartbeat.json"])
    assert hb["deadman_seconds"] == 720 and hb["token"] == TOKEN and hb["runtime_name"] == "runtimes/rt-1"
    assert hb["quota_project"] == "gc-labs-test" and hb["token_expires_at"] > time.time()
    assert 0 < hb["token_expires_in"] <= 3600  # counted on the VM's clock, not the PC's
    assert handle.runtime_id == "rt-1" and handle.gpu_name == "NVIDIA L4" and handle.vram_total_gb == 24.2
    assert handle.extra["ollama_version"] == "0.40.22"
    states = [s for s, _ in seen]
    assert states[0] == S.PROVISIONING and set(states[1:]) == {S.INSTALLING}
    assert "Opening a secure tunnel" in [d for _, d in seen]
    async with backend.ollama_client(handle, timeout=5) as client:
        assert (await client.get("/api/version")).status_code == 200
    await backend.release(handle)


async def test_provision_never_logs_the_token(caplog):
    caplog.set_level("DEBUG")
    backend, _ = make()
    handle, _ = await provision(backend)
    await backend.heartbeat(handle)
    await backend.release(handle)
    assert TOKEN not in caplog.text and "proxy-1" not in caplog.text


async def test_agent_failure_deletes_the_runtime():
    backend, colab = make(FakeColab(agent_log="AGENT installing\ncurl: (6) Could not resolve host\n"
                                              "AGENT FAILED install rc=6\n"))
    with pytest.raises(BackendError, match="install rc=6"):
        await provision(backend)
    assert colab.deleted == ["rt-1"] and colab.live == {}


async def test_agent_exit_without_ready_deletes_the_runtime():
    colab = FakeColab(agent_log="AGENT installing\nTraceback ...\n")
    backend, _ = make(colab)
    orig = FakeRuntime.launch

    async def launch_and_exit(self, code, log, exit_file):
        await orig(self, code, log, exit_file)
        self.files[exit_file] = b"1"

    FakeRuntime.launch = launch_and_exit
    try:
        with pytest.raises(BackendError, match="exit 1"):
            await provision(backend)
    finally:
        FakeRuntime.launch = orig
    assert colab.deleted == ["rt-1"]


async def test_launch_dropped_after_start_is_not_repeated():
    colab = FakeColab()
    backend, _ = make(colab)
    orig = colab.start

    async def start(hw, **kw):
        rt = await orig(hw, **kw)
        rt.fail_launch_after_start = True
        return rt

    colab.start = start
    handle, _ = await provision(backend)
    assert handle.extra["rt"].launches == 1
    await backend.release(handle)


async def test_uploads_retry_timeouts():
    colab = FakeColab()
    backend, _ = make(colab)
    orig = colab.start

    async def start(hw, **kw):
        rt = await orig(hw, **kw)
        rt.fail_uploads = 2
        return rt

    colab.start = start
    handle, _ = await provision(backend)
    assert f"{REL_DIR}/config.json" in handle.extra["rt"].files
    await backend.release(handle)


async def test_missing_metrics_fall_back_to_the_accelerator_name():
    backend, _ = make(FakeColab(metrics=None))
    handle, _ = await provision(backend, "T4")
    assert handle.gpu_name == "T4" and handle.vram_total_gb == 0.0
    await backend.release(handle)


@pytest.mark.parametrize("error, kind", [
    (RuntimeError("Colab operation failed: {'code': 8, 'message': 'RESOURCE_EXHAUSTED'}"), CapacityUnavailable),
    (TimeoutError("Colab operation timed out"), CapacityUnavailable),
    (PermissionError("401"), AuthExpired),
    (RuntimeError("something odd"), BackendError),
])
async def test_start_errors_are_classified(error, kind):
    backend, colab = make(FakeColab(start_error=error))
    with pytest.raises(kind) as info:
        await provision(backend)
    assert type(info.value) is kind
    assert colab.deleted == ["rt-1"]  # the create may have gone through anyway: delete by the name we chose


async def test_signed_out_raises_auth_expired_without_calling_colab():
    backend, colab = make(creds=FakeCreds(error=AuthExpired("Not signed in")))
    with pytest.raises(AuthExpired):
        await provision(backend)
    assert colab.started == []


def test_construction_needs_no_sign_in():
    ColabBackend(Settings())  # must not touch Google: the app starts signed out


# ---------------------------------------------------------------------- running
async def test_heartbeat_rewrites_the_switch_and_reads_metrics():
    backend, colab = make()
    handle, _ = await provision(backend)
    rt = colab.live["rt-1"]
    del rt.files[f"{REL_DIR}/heartbeat.json"]
    m = await backend.heartbeat(handle)
    assert json.loads(rt.files[f"{REL_DIR}/heartbeat.json"])["token"] == TOKEN
    assert m.gpu_name == "NVIDIA L4" and m.vram_used_gb == 0.5 and m.vram_total_gb == 24.2
    assert m.gpu_util_pct == 3.0 and m.ram_total_gb == 56.9 and m.loaded_models == ("qwen3:8b",)
    assert handle.extra["tunnel"].ensured == 1
    assert rt.refreshes == 0  # proxy token still has an hour
    await backend.release(handle)


async def test_heartbeat_refreshes_a_proxy_token_that_is_about_to_expire():
    backend, colab = make()
    handle, _ = await provision(backend)
    rt = colab.live["rt-1"]
    rt.expire_time = rfc3339(120)
    await backend.heartbeat(handle)
    assert rt.refreshes == 1 and rt.token == "proxy-2"
    await backend.release(handle)


async def test_tunnel_reopen_uses_a_fresh_proxy_token():
    backend, colab = make()
    handle, _ = await provision(backend)
    rt, tunnel = colab.live["rt-1"], handle.extra["tunnel"]
    rt.expire_time = rfc3339(60)
    assert await tunnel.url_and_token() == (rt.url, "proxy-2")
    await backend.release(handle)


async def test_heartbeat_on_a_reclaimed_runtime_raises_runtime_gone():
    backend, colab = make()
    handle, _ = await provision(backend)
    rt = colab.live.pop("rt-1")  # Colab took it back
    rt.fail_downloads = True
    rt.fail_uploads = 99
    with pytest.raises(RuntimeGone):
        await backend.heartbeat(handle)
    await backend.release(handle)


async def test_heartbeat_failure_on_a_live_runtime_is_an_ordinary_error():
    backend, colab = make()
    handle, _ = await provision(backend)
    colab.live["rt-1"].fail_uploads = 99
    with pytest.raises(BackendError) as info:
        await backend.heartbeat(handle)
    assert not isinstance(info.value, RuntimeGone)
    await backend.release(handle)


async def test_ollama_client_without_a_tunnel_is_runtime_gone():
    backend, _ = make()
    handle, _ = await provision(backend)
    await backend.release(handle)
    handle.extra["tunnel"].port = None
    with pytest.raises(RuntimeGone):
        backend.ollama_client(handle)


# ---------------------------------------------------------------------- catalogue, balance, stop
async def test_accelerators_are_gpus_only_one_row_each():
    backend, _ = make()
    opts = await backend.accelerators()
    assert [(o.accelerator, o.eligible) for o in opts] == [("T4", True), ("L4", True), ("H100", False)]


async def test_balance_is_live():
    backend, _ = make()
    b = await backend.balance()
    assert (b.units, b.burn_per_hour, b.estimated) == (359.6, 4.82, False)


async def test_release_closes_the_tunnel_and_deletes():
    backend, colab = make()
    handle, _ = await provision(backend)
    await backend.release(handle)
    assert handle.extra["tunnel"].closed and colab.deleted == ["rt-1"]
    assert await backend.list_runtimes() == []


async def test_orphan_recovery_lists_and_deletes_by_id():
    backend, colab = make()
    handle, _ = await provision(backend)
    assert await backend.list_runtimes() == ["rt-1"]
    await backend.release_by_id("rt-1")
    assert colab.live == {}
    await backend.aclose()
    assert handle.extra["tunnel"].closed


# ---------------------------------------------------------------------- with the manager
async def test_manager_start_pull_warm_up_stop(tmp_path):
    backend, colab = make()
    bus = EventBus()
    mgr = RuntimeManager(backend, bus, state_file=tmp_path / "active.json")
    with bus.subscribe("state") as sub:
        await mgr.start("L4", model="qwen3:8b")
        details = [e.data["detail"] for e in sub.drain()]
    assert mgr.ready and mgr.model == "qwen3:8b"
    assert "Warming up qwen3:8b" in details
    fake = mgr.handle.extra["tunnel"].server.fake
    assert ("POST", "/api/generate") in fake.requests
    await mgr.stop()
    assert colab.deleted == ["rt-1"]


# ---------------------------------------------------------------------- helpers
def test_seconds_left_parses_google_timestamps():
    assert 3500 < _seconds_left(rfc3339(3600)) <= 3600
    assert _seconds_left("") == 0 and _seconds_left("garbage") == 0


def test_classify_keeps_auth_and_service_problems_apart():
    assert isinstance(_classify(RuntimeError("403 SERVICE_DISABLED"), "x"), AuthExpired)
    assert isinstance(_classify(RuntimeError("UNAUTHENTICATED"), "x"), AuthExpired)
    assert type(_classify(RuntimeError("RESOURCE_EXHAUSTED"), "x")) is BackendError  # only at start
    assert isinstance(_classify(RuntimeError("RESOURCE_EXHAUSTED"), "x", capacity=True), CapacityUnavailable)


def test_paths_are_relative_to_the_jupyter_root():
    assert not AGENT_LOG.startswith("/") and not AGENT_EXIT.startswith("/") and REL_DIR == "content/gc_labs"


def test_make_backend_builds_colab_without_signing_in():
    from colab_bridge.config import BackendKind
    from colab_bridge.controller import make_backend

    assert isinstance(make_backend(Settings(backend=BackendKind.COLAB)), ColabBackend)


async def test_offline_sign_in_is_a_backend_error_not_a_crash():
    backend, _ = make(creds=FakeCreds(error=ConnectionError("Can't reach Google")))
    with pytest.raises(BackendError):
        await backend.accelerators()


async def test_forget_sign_in_rebuilds_the_client():
    built = []

    async def factory(_creds):
        built.append(1)
        return FakeColab()

    backend = ColabBackend(Settings(), credentials=FakeCreds(), colab_factory=factory, sleep=no_sleep)
    await backend.accelerators()
    await backend.accelerators()
    backend.forget_sign_in()
    await backend.accelerators()
    assert len(built) == 2


async def test_cancel_during_create_still_deletes_the_named_runtime():
    """A stop or app exit while Colab is still creating the VM must not leave a paid runtime behind."""
    colab = FakeColab()
    backend, _ = make(colab)
    gate = asyncio.Event()
    orig = colab.start

    async def slow_start(hw, **kw):
        await gate.wait()
        return await orig(hw, **kw)

    colab.start = slow_start
    reserved = []
    task = asyncio.create_task(backend.provision("L4", dict(OLLAMA_ENV), lambda *_: None, reserved.append))
    await asyncio.sleep(0)
    assert reserved == ["rt-1"]  # recorded before the create was even sent
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0)
    assert colab.deleted == ["rt-1"]


async def test_heartbeat_is_rewritten_during_a_slow_install(monkeypatch):
    monkeypatch.setattr(colab_mod, "INSTALL_HEARTBEAT_S", 0)
    colab = FakeColab(agent_log="AGENT installing\n")
    backend, _ = make(colab)
    polls = 0
    orig = colab.start

    async def start(hw, **kw):
        rt = await orig(hw, **kw)
        orig_download = rt.download

        async def download(path):
            nonlocal polls
            if path == AGENT_LOG:
                polls += 1
                if polls > 3:
                    rt.files[AGENT_LOG] = READY_LOG.encode()
            return await orig_download(path)
        rt.download = download
        return rt

    colab.start = start
    writes = []
    orig_hb = backend._write_heartbeat

    async def hb(rt):
        writes.append(time.time())
        await orig_hb(rt)
    backend._write_heartbeat = hb
    handle, _ = await provision(backend)
    assert len(writes) >= 3  # the first one, then one per slow poll
    await backend.release(handle)


@pytest.mark.parametrize("setting, expected", [(False, False), (True, True)])
async def test_t4_machine_follows_the_high_ram_setting(setting, expected):
    backend, colab = make(high_ram=setting)
    await backend.accelerators()  # the account offers T4 as standard and high-RAM
    handle, _ = await provision(backend, "T4")
    assert colab.high_mem == [expected]
    await backend.release(handle)


def test_a_plan_with_one_machine_shape_gets_that_shape():
    backend, _ = make(high_ram=False)
    backend._shapes = {"A100": {"SHAPE_HIGHMEM"}, "L4": {"SHAPE_STANDARD"}}
    assert backend._high_mem("A100") is True  # the only A100 this plan offers
    backend.settings.high_ram = True
    assert backend._high_mem("L4") is False


async def collect_restore(backend, handle, model="gemma4:26b"):
    return [m async for m in backend.restore_model(handle, model)]


async def test_drive_cache_is_left_alone_when_off():
    backend, colab = make()
    handle, _ = await provision(backend)
    assert await collect_restore(backend, handle) == [] and await backend.save_model(handle, "m") is None
    assert colab.cache_jobs == []


async def test_drive_cache_restore_reports_progress_and_success():
    colab = FakeColab()
    colab.cache_log["restore"] = ["progress 0 2000", "progress 1000 2000", "DONE restored 0.0 GB"]
    backend, _ = make(colab, drive_cache=True)
    handle, _ = await provision(backend)
    msgs = await collect_restore(backend, handle)
    assert msgs == [{"status": "restoring from Drive", "completed": 0, "total": 2000},
                    {"status": "restoring from Drive", "completed": 1000, "total": 2000},
                    {"status": "success", "from_cache": True}]
    rt = colab.live[handle.runtime_id]
    token = json.loads(rt.files[f"{REL_DIR}/drive_token.json"])
    assert token["token"] == "drive-token" and token["quota_project"] == "gc-labs-test"
    cmd, code = colab.cache_jobs[0]
    assert cmd == "restore" and '\\"model\\": \\"gemma4:26b\\"' in code.split("\n", 1)[0]


async def test_drive_cache_miss_and_save():
    colab = FakeColab()
    backend, _ = make(colab, drive_cache=True)
    handle, _ = await provision(backend)
    assert await collect_restore(backend, handle) == []  # not cached: the caller downloads it
    assert await backend.save_model(handle, "gemma4:26b") == "DONE saved 1.0 GB"


async def test_drive_cache_without_drive_access_is_skipped():
    from colab_bridge.backends.base import AuthExpired
    backend, colab = make(drive_cache=True)
    handle, _ = await provision(backend)
    backend.creds.error = AuthExpired("no Drive scope")
    msgs = await collect_restore(backend, handle)
    assert msgs and "skipped" in msgs[0]["status"] and colab.cache_jobs == []


async def test_a_cache_job_that_dies_is_reported():
    colab = FakeColab()
    colab.cache_log["save"] = ["progress 0 10"]
    backend, _ = make(colab, drive_cache=True)
    handle, _ = await provision(backend)
    rt = colab.live[handle.runtime_id]
    real_launch = rt.launch

    async def launch(code, log, exit_file):
        await real_launch(code, log, exit_file)
        rt.files[exit_file] = b"1"

    rt.launch = launch
    assert (await backend.save_model(handle, "m")).startswith("FAILED the cache job stopped")


async def test_heartbeat_renews_the_machines_drive_token():
    backend, colab = make(drive_cache=True)
    handle, _ = await provision(backend)
    await collect_restore(backend, handle)
    rt = colab.live[handle.runtime_id]
    rt.files.pop(f"{REL_DIR}/drive_token.json")
    await backend.heartbeat(handle)
    assert f"{REL_DIR}/drive_token.json" not in rt.files  # still fresh
    handle.extra["drive_token_at"] -= colab_mod.DRIVE_TOKEN_EVERY_S + 1
    await backend.heartbeat(handle)
    assert f"{REL_DIR}/drive_token.json" in rt.files
