import json

import pytest
from pydantic import ValidationError

from colab_bridge.config import BackendKind, Settings, data_dir, settings_path


def test_defaults_match_decisions():
    s = Settings()
    assert (s.ui_host, s.ui_port, s.proxy_port) == ("127.0.0.1", 7860, 11434)
    assert s.require_api_key is True  # D8
    assert s.auto_start_on_request is True  # D5
    assert s.deadman_minutes == 10  # D6
    assert s.stop_on_sleep is True  # D6
    assert s.save_external_chats is True and s.save_completion_requests is False  # D7
    assert s.backend == BackendKind.COLAB


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.5", "example.com"])
def test_non_loopback_hosts_rejected(host):
    with pytest.raises(ValidationError):
        Settings(proxy_host=host)
    with pytest.raises(ValidationError):
        Settings(ui_host=host)


def test_accelerator_normalised():
    assert Settings(accelerator="l4").accelerator == "L4"
    assert Settings(accelerator="AUTO").accelerator == "auto"


def test_roundtrip_and_unknown_keys(isolated_home):
    s = Settings(idle_timeout_minutes=60, allowed_origins=["http://localhost:3000"])
    s.save()
    raw = json.loads(settings_path().read_text())
    raw["some_future_key"] = 1
    settings_path().write_text(json.dumps(raw))
    loaded = Settings.load()
    assert loaded.idle_timeout_minutes == 60
    assert loaded.allowed_origins == ["http://localhost:3000"]


def test_corrupt_file_is_moved_aside(isolated_home):
    data_dir()
    settings_path().write_text("{not json")
    assert Settings.load() == Settings()
    assert settings_path().with_suffix(".corrupt.json").exists()
    assert not settings_path().exists()


def test_invalid_values_in_file_fall_back(isolated_home):
    data_dir()
    settings_path().write_text(json.dumps({"proxy_host": "0.0.0.0"}))
    assert Settings.load().proxy_host == "127.0.0.1"
