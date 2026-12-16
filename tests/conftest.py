import pytest


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Every test gets its own data directory; nothing touches the real %APPDATA%."""
    home = tmp_path / "home"
    monkeypatch.setenv("COLAB_BRIDGE_HOME", str(home))
    return home
