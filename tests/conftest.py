import pytest


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Every test gets its own data directory; nothing touches the real %APPDATA%."""
    home = tmp_path / "home"
    monkeypatch.setenv("COLAB_BRIDGE_HOME", str(home))
    return home



@pytest.fixture
async def make_ctrl(tmp_path):
    """Build AppControllers on FakeBackend with fast timings; releases and closes them afterwards."""
    from colab_bridge.auth.secrets import FileBackend, SecretStore
    from colab_bridge.backends.fake import FakeBackend
    from colab_bridge.config import BackendKind, Settings
    from colab_bridge.controller import AppController

    made = []

    def factory(*, backend=None, activity=None, **overrides):
        settings = Settings(backend=BackendKind.FAKE, default_model="qwen3:8b", **overrides)
        backend = backend or FakeBackend(preinstalled_models=("qwen3:8b",))
        ctrl = AppController(settings, backend=backend, activity=activity,
                             secrets=SecretStore(FileBackend(tmp_path / f"secrets{len(made)}.dat")))
        made.append(ctrl)
        return ctrl

    yield factory
    for c in made:
        await c.aclose()
