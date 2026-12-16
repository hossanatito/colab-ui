import json

import httpx
import pytest

from colab_bridge.backends.fake_ollama import FakeOllama, FakeOllamaServer


@pytest.fixture
async def server():
    srv = FakeOllamaServer(FakeOllama(models=["m:1"]))
    await srv.start()
    yield srv
    await srv.stop()


async def test_native_chat_streams_ndjson_with_thinking(server):
    async with httpx.AsyncClient(base_url=server.url) as c:
        async with c.stream("POST", "/api/chat", json={"model": "m:1", "think": True,
                                                       "messages": [{"role": "user", "content": "hi there"}]}) as r:
            assert r.headers["content-type"].startswith("application/x-ndjson")
            lines = [json.loads(line) async for line in r.aiter_lines() if line]
    thinking = "".join(x["message"].get("thinking", "") for x in lines)
    content = "".join(x["message"]["content"] for x in lines)
    assert thinking == "Let me think about this."
    assert content == "Fake reply to: hi there"
    assert lines[-1]["done"] and lines[-1]["eval_count"] == 5 and lines[-1]["eval_duration"] > 0


async def test_openai_sse(server):
    async with httpx.AsyncClient(base_url=server.url) as c:
        async with c.stream("POST", "/v1/chat/completions", json={
                "model": "m:1", "stream": True, "messages": [{"role": "user", "content": "x"}]}) as r:
            events = [line async for line in r.aiter_lines() if line.startswith("data: ")]
    assert events[-1] == "data: [DONE]"
    text = "".join(json.loads(e[6:])["choices"][0]["delta"].get("content", "") for e in events[:-1])
    assert text == "Fake reply to: x"


async def test_pull_adds_model_and_unknown_model_404(server):
    async with httpx.AsyncClient(base_url=server.url) as c:
        assert (await c.post("/api/chat", json={"model": "new:1", "messages": []})).status_code == 404
        r = await c.post("/api/pull", json={"model": "new:1"})
        statuses = [json.loads(x)["status"] for x in r.text.splitlines()]
        assert statuses[0] == "pulling manifest" and statuses[-1] == "success"
        tags = (await c.get("/api/tags")).json()["models"]
        assert {"m:1", "new:1"} <= {t["name"] for t in tags}
        assert (await c.post("/api/pull", json={"model": "missing:1"})).status_code == 404
