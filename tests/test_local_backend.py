import pytest

from colab_bridge.backends.base import BackendError
from colab_bridge.backends.fake_ollama import FakeOllama, FakeOllamaServer
from colab_bridge.backends.local import LocalOllamaBackend
from colab_bridge.events import EventBus
from colab_bridge.runtime.manager import RuntimeManager


async def test_local_backend_against_a_running_ollama(tmp_path):
    srv = FakeOllamaServer(FakeOllama(models=["qwen3:8b"]))
    await srv.start()
    try:
        mgr = RuntimeManager(LocalOllamaBackend(srv.url), EventBus(), state_file=tmp_path / "a.json")
        await mgr.start("LOCAL", model="qwen3:8b")
        async with mgr.client() as c:
            r = await c.post("/api/chat", json={"model": "qwen3:8b", "stream": False,
                                                "messages": [{"role": "user", "content": "yo"}]})
        assert r.json()["message"]["content"] == "Fake reply to: yo"
        metrics = await mgr.backend.heartbeat(mgr.handle)
        assert metrics.loaded_models == ("qwen3:8b",)
        await mgr.stop()
    finally:
        await srv.stop()


async def test_local_backend_not_running():
    backend = LocalOllamaBackend("http://127.0.0.1:9")
    with pytest.raises(BackendError, match="No Ollama"):
        await backend.provision("LOCAL", {}, lambda *a: None)
