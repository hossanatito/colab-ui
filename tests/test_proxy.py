"""The local API end to end: a real proxy server in front of FakeBackend's fake Ollama."""

import asyncio
import json
import socket
import time

import httpx
import pytest

from colab_bridge.backends.fake import FakeBackend
from colab_bridge.proxy import server as proxy_server
from colab_bridge.proxy.server import ProxyServer
from colab_bridge.runtime.state import RuntimeState as S


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
async def proxied(make_ctrl):
    servers = []

    async def factory(**overrides):
        backend = overrides.pop("backend", None) or FakeBackend(preinstalled_models=("qwen3:8b",), token_delay=0.0)
        overrides.setdefault("proxy_port", free_port())
        overrides.setdefault("proxy_port_fallback", free_port())
        ctrl = make_ctrl(backend=backend, **overrides)
        srv = ProxyServer(ctrl)
        await srv.start()
        servers.append(srv)
        client = httpx.AsyncClient(base_url=srv.url, timeout=30,
                                   headers={"Authorization": f"Bearer {ctrl.api_key}"})
        servers.append(client)
        return ctrl, srv, client

    yield factory
    for s in reversed(servers):
        await (s.aclose() if isinstance(s, httpx.AsyncClient) else s.stop())


def ndjson(resp_text):
    return [json.loads(line) for line in resp_text.splitlines() if line.strip()]


async def test_banner_needs_no_key_but_api_does(proxied):
    ctrl, srv, client = await proxied()
    async with httpx.AsyncClient(base_url=srv.url) as anon:
        r = await anon.get("/")
        assert r.status_code == 200 and r.text == "Ollama is running"
        r = await anon.get("/api/tags")
        assert r.status_code == 401 and "API key" in r.json()["error"]
        r = await anon.get("/v1/models")
        assert r.json()["error"]["type"] == "authentication_error"  # OpenAI-shaped on /v1
        r = await anon.get("/api/tags", headers={"x-api-key": ctrl.api_key})
        assert r.status_code == 200


async def test_dns_rebinding_host_refused(proxied):
    ctrl, srv, client = await proxied()
    r = await client.get("/api/tags", headers={"Host": "evil.example:11434"})
    assert r.status_code == 403


async def test_cors_preflight_for_allowed_origin_only(proxied):
    ctrl, srv, client = await proxied(allowed_origins=["http://localhost:3000"])
    r = await client.options("/api/chat", headers={"Origin": "http://localhost:3000"})
    assert r.status_code == 204 and r.headers["access-control-allow-origin"] == "http://localhost:3000"
    r = await client.options("/api/chat", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    # the dashboard's own origin is always allowed
    r = await client.get("/api/tags", headers={"Origin": f"http://127.0.0.1:{ctrl.settings.ui_port}"})
    assert r.status_code == 200


async def test_offline_listings_cost_nothing(proxied):
    ctrl, srv, client = await proxied()
    r = await client.get("/api/tags")
    assert r.headers.get("x-bridge-offline") == "1"
    assert [m["name"] for m in r.json()["models"]] == ["qwen3:8b"]
    assert (await client.get("/api/ps")).json() == {"models": []}
    assert (await client.get("/v1/models")).json()["data"][0]["id"] == "qwen3:8b"
    assert ctrl.runtime.handle is None  # nothing was started


async def test_chat_wakes_gpu_streams_and_is_saved(proxied):
    ctrl, srv, client = await proxied()
    sub = ctrl.bus.subscribe("toast", "proxy.request")
    body = {"model": "qwen3:8b", "messages": [{"role": "user", "content": "hello there"}], "think": True}
    r = await client.post("/api/chat", json=body, headers={"User-Agent": "Continue/1.0"})
    assert r.status_code == 200
    parts = ndjson(r.text)
    assert "".join(p["message"].get("content", "") for p in parts) == "Fake reply to: hello there"
    assert parts[-1]["done"] is True
    assert ctrl.runtime.ready and ctrl.activity.in_flight == 0

    events = sub.drain()
    assert any(e.topic == "toast" and "Continue" in e.data["text"] for e in events)
    req = next(e for e in events if e.topic == "proxy.request")
    assert req.data["status"] == 200 and req.data["client"] == "Continue" and req.data["tok_per_s"] == 50.0
    assert ctrl.last_tok_s == 50.0

    threads = ctrl.store.list_threads()
    assert len(threads) == 1 and threads[0].source == "Continue"
    msgs = ctrl.store.messages(threads[0].id)
    assert [m.role for m in msgs] == ["user", "assistant"]
    assert msgs[1].thinking == "Let me think about this." and msgs[1].tok_per_s == 50.0
    log = ctrl.store.recent_requests()
    assert log[0]["path"] == "/api/chat" and log[0]["thread_id"] == threads[0].id

    # Next turn of the same conversation continues the same thread.
    body["messages"] += [{"role": "assistant", "content": "Fake reply to: hello there"},
                         {"role": "user", "content": "and again"}]
    r = await client.post("/api/chat", json=body, headers={"User-Agent": "Continue/1.0"})
    assert r.status_code == 200
    assert len(ctrl.store.list_threads()) == 1
    assert len(ctrl.store.messages(threads[0].id)) == 4


async def test_openai_non_streaming_and_completion_log_only(proxied):
    ctrl, srv, client = await proxied()
    await ctrl.start_runtime()
    r = await client.post("/v1/chat/completions",
                          json={"model": "qwen3:8b", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "Fake reply to: hi"
    r = await client.post("/api/generate", json={"model": "qwen3:8b", "prompt": "def f(", "suffix": ")",
                                                 "stream": False})
    assert r.status_code == 200
    assert len(ctrl.store.list_threads()) == 1  # the FIM request went to the log only
    assert {row["kind"] for row in ctrl.store.recent_requests()} == {"chat", "completion"}


async def test_listing_cached_while_ready_then_served_offline(proxied):
    ctrl, srv, client = await proxied()
    await ctrl.start_runtime()
    live = (await client.get("/api/tags")).json()
    assert "x-bridge-offline" not in (await client.get("/api/tags")).headers
    show = (await client.post("/api/show", json={"model": "qwen3:8b"})).json()
    await ctrl.stop_runtime()
    r = await client.get("/api/tags")
    assert r.headers.get("x-bridge-offline") == "1" and r.json() == live
    assert (await client.post("/api/show", json={"model": "qwen3:8b"})).json() == show


async def test_auto_start_off_gives_ollama_and_openai_shaped_503(proxied):
    ctrl, srv, client = await proxied(auto_start_on_request=False)
    r = await client.post("/api/chat", json={"model": "qwen3:8b", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 503 and "auto-start" in r.json()["error"]
    r = await client.post("/v1/chat/completions", json={"model": "qwen3:8b", "messages": []})
    assert r.status_code == 503 and r.json()["error"]["type"] == "service_unavailable"
    assert ctrl.runtime.handle is None


async def test_no_rewake_during_cooldown_after_idle_stop(proxied):
    ctrl, srv, client = await proxied(wake_cooldown_minutes=5)
    await ctrl.start_runtime()
    ctrl.activity.last_activity -= 10 ** 6
    await ctrl.idle.tick()
    assert ctrl.runtime.handle is None
    r = await client.post("/api/chat", json={"model": "qwen3:8b", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 503 and int(r.headers["retry-after"]) > 200
    assert ctrl.runtime.handle is None
    # the dashboard can always start it
    await ctrl.wake.ensure_ready("Dashboard", from_ui=True, wait_s=10)
    assert ctrl.runtime.ready


async def test_balance_floor_blocks_wake(proxied):
    ctrl, srv, client = await proxied(backend=FakeBackend(start_balance=1.0, preinstalled_models=("qwen3:8b",)))
    await ctrl.balance_monitor.tick()
    r = await client.post("/api/chat", json={"model": "qwen3:8b", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 503 and "below your minimum" in r.json()["error"]


async def test_wake_wait_zero_returns_503_but_starts(proxied):
    ctrl, srv, client = await proxied(wake_wait_seconds=0)
    r = await client.post("/api/embed", json={"model": "qwen3:8b", "input": "x"})
    assert r.status_code == 503 and r.headers["retry-after"] == "120"
    await asyncio.wait_for(ctrl.wake.ensure_ready("t", wait_s=10), 10)
    assert ctrl.runtime.ready


async def test_concurrent_requests_share_one_start(proxied):
    backend = FakeBackend(preinstalled_models=("qwen3:8b",), delay=0.3)
    ctrl, srv, client = await proxied(backend=backend)
    body = {"model": "qwen3:8b", "messages": [{"role": "user", "content": "x"}], "stream": False}
    rs = await asyncio.gather(*(client.post("/api/chat", json=body) for _ in range(4)))
    assert [r.status_code for r in rs] == [200] * 4
    assert len(backend.provision_attempts) == 1


async def test_sse_request_gets_keepalives_while_gpu_boots(proxied, monkeypatch):
    monkeypatch.setattr(proxy_server, "KEEPALIVE_SECONDS", 0.05)
    ctrl, srv, client = await proxied(backend=FakeBackend(preinstalled_models=("qwen3:8b",), delay=0.3))
    body = {"model": "qwen3:8b", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    async with client.stream("POST", "/v1/chat/completions", json=body) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        text = "".join([c async for c in r.aiter_text()])
    assert text.startswith(": waking the GPU")
    data = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]
    assert "".join(d["choices"][0]["delta"].get("content") or "" for d in data) == "Fake reply to: hi"
    assert text.rstrip().endswith("data: [DONE]")
    assert len(ctrl.store.list_threads()) == 1


async def test_streams_are_not_buffered(proxied):
    backend = FakeBackend(preinstalled_models=("qwen3:8b",), token_delay=0.15)
    ctrl, srv, client = await proxied(backend=backend)
    await ctrl.start_runtime()
    words = " ".join(f"w{i}" for i in range(8))
    body = {"model": "qwen3:8b", "messages": [{"role": "user", "content": words}]}
    arrivals = []
    t0 = time.perf_counter()
    async with client.stream("POST", "/api/chat", json=body) as r:
        async for _line in r.aiter_lines():
            arrivals.append(time.perf_counter() - t0)
    # ~11 tokens at 0.15 s each: the first must arrive long before the last.
    assert len(arrivals) > 5
    assert arrivals[0] < 0.5 and arrivals[-1] - arrivals[0] > 1.0


async def test_client_disconnect_mid_stream_is_recorded(proxied):
    backend = FakeBackend(preinstalled_models=("qwen3:8b",), token_delay=0.1)
    ctrl, srv, client = await proxied(backend=backend)
    await ctrl.start_runtime()
    body = {"model": "qwen3:8b", "messages": [{"role": "user", "content": "a b c d e f g h i j k"}]}
    async with client.stream("POST", "/api/chat", json=body) as r:
        async for _ in r.aiter_lines():
            break
    for _ in range(50):
        if ctrl.activity.in_flight == 0 and ctrl.store.recent_requests():
            break
        await asyncio.sleep(0.05)
    assert ctrl.activity.in_flight == 0
    assert ctrl.store.recent_requests()[0]["path"] == "/api/chat"


async def test_upstream_errors_pass_through(proxied):
    ctrl, srv, client = await proxied()
    await ctrl.start_runtime()
    r = await client.post("/api/chat", json={"model": "nope:1b", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 404 and "not found" in r.json()["error"]
    assert ctrl.store.list_threads() == []
    assert ctrl.store.recent_requests()[0]["status"] == 404


async def test_body_size_limit(proxied, monkeypatch):
    monkeypatch.setattr(proxy_server, "MAX_BODY", 1000)
    ctrl, srv, client = await proxied()
    r = await client.post("/api/chat", content=b"x" * 2000, headers={"content-type": "application/json"})
    assert r.status_code == 413


async def test_port_conflict_falls_back(make_ctrl):
    busy = socket.socket()
    busy.bind(("127.0.0.1", 0))
    busy.listen(1)
    try:
        port, fallback = busy.getsockname()[1], free_port()
        ctrl = make_ctrl(proxy_port=port, proxy_port_fallback=fallback)
        srv = ProxyServer(ctrl)
        await srv.start()
        try:
            assert srv.port == fallback and "another program" in srv.conflict
        finally:
            await srv.stop()
    finally:
        busy.close()


async def test_local_backend_never_shadows_its_own_ollama(make_ctrl):
    from colab_bridge.config import BackendKind

    port, fallback = free_port(), free_port()
    ctrl = make_ctrl(proxy_port=port, proxy_port_fallback=fallback)
    ctrl.settings.backend = BackendKind.LOCAL
    ctrl.settings.local_ollama_url = f"http://127.0.0.1:{port}"
    srv = ProxyServer(ctrl)
    await srv.start()
    try:
        assert srv.port == fallback
    finally:
        await srv.stop()


async def test_runtime_reclaimed_mid_session_gives_503_then_rewakes(proxied):
    backend = FakeBackend(preinstalled_models=("qwen3:8b",))
    ctrl, srv, client = await proxied(backend=backend)
    await ctrl.start_runtime()
    backend.simulate_reclaim(ctrl.runtime.handle)
    await ctrl.heartbeat.tick()
    assert ctrl.runtime.state is S.RECLAIMED
    body = {"model": "qwen3:8b", "messages": [{"role": "user", "content": "x"}], "stream": False}
    r = await client.post("/api/chat", json=body)
    assert r.status_code == 200 and ctrl.runtime.ready


async def raw_post(url: str, path: str, key: str) -> int:
    """Send ``path`` byte for byte (httpx would clean up "//" and "..")."""
    host, port = url.removeprefix("http://").split(":")
    reader, writer = await asyncio.open_connection(host, int(port))
    body = b'{"model": "qwen3:8b", "messages": []}'
    writer.write(f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {key}\r\n"
                 f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
                 .encode() + body)
    await writer.drain()
    status = int((await reader.readline()).split()[1])
    writer.close()
    return status


@pytest.mark.parametrize("path", ["//x/api/chat", "/api/chat%3Fx", "/api/../api/chat", "/api/chat%00"])
async def test_ambiguous_paths_are_refused(proxied, path):
    """What is checked and classified must be exactly what is forwarded."""
    ctrl, srv, client = await proxied()
    assert await raw_post(srv.url, path, ctrl.api_key) == 400
    assert ctrl.runtime.handle is None  # nothing woke


async def test_a_get_never_wakes_the_gpu(proxied):
    """An <img src=.../api/chat> or a link from any page must not start a paid GPU."""
    ctrl, srv, client = await proxied(require_api_key=False)
    r = await client.get("/api/chat")
    assert r.status_code == 503 and ctrl.runtime.handle is None


async def test_cross_site_request_without_origin_is_refused(proxied):
    ctrl, srv, client = await proxied(require_api_key=False)
    r = await client.post("/api/chat", headers={"Sec-Fetch-Site": "cross-site"}, json={"model": "qwen3:8b"})
    assert r.status_code == 403 and ctrl.runtime.handle is None
    r = await client.get("/api/tags", headers={"Sec-Fetch-Site": "none"})  # typed in the address bar
    assert r.status_code == 200


async def test_the_banner_path_is_open_only_for_reads(proxied):
    ctrl, srv, client = await proxied()
    async with httpx.AsyncClient(base_url=srv.url) as anon:
        assert (await anon.post("/", content=b"x")).status_code == 401


async def test_preflight_echoes_requested_headers_for_allowed_origins(proxied):
    ctrl, srv, client = await proxied(allowed_origins=["http://localhost:3000"])
    r = await client.options("/v1/chat/completions", headers={
        "Origin": "http://localhost:3000", "Access-Control-Request-Headers": "authorization, x-stainless-os"})
    assert r.headers["access-control-allow-headers"] == "authorization, x-stainless-os"


async def test_a_tap_failure_does_not_break_the_stream(proxied, monkeypatch):
    ctrl, srv, client = await proxied()
    await ctrl.start_runtime()

    def boom(self, chunk, now):
        raise ValueError("parser bug")
    monkeypatch.setattr(proxy_server.StreamTap, "feed", boom)
    r = await client.post("/api/chat", json={"model": "qwen3:8b", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and ndjson(r.text)[-1]["done"]


def test_refusals_are_logged_in_full_then_counted(caplog):
    import logging

    from colab_bridge.proxy.server import RefusalLog

    now = [0.0]
    refusals = RefusalLog(clock=lambda: now[0])
    with caplog.at_level(logging.INFO, logger="colab_bridge.proxy.server"):
        for i in range(RefusalLog.FULL + 30):
            refusals.note(f"request {i}")
        full = [r for r in caplog.records if "request " in r.getMessage()]
        assert len(full) == RefusalLog.FULL  # a flood doesn't push the real diagnostics out of the log
        now[0] = RefusalLog.PERIOD_S + 1
        refusals.note("after a minute")
    assert "Refused 30 more requests" in caplog.text and "after a minute" in caplog.text
