import pytest

from colab_bridge.win.single_instance import AlreadyRunning, SingleInstance


def test_second_instance_is_refused(tmp_path):
    first = SingleInstance(tmp_path / "lock")
    first.acquire({"ui_url": "http://127.0.0.1:7860"})
    try:
        with pytest.raises(AlreadyRunning) as exc:
            SingleInstance(tmp_path / "lock").acquire()
        assert exc.value.info["ui_url"] == "http://127.0.0.1:7860"
    finally:
        first.release()
    # Free again after release.
    with SingleInstance(tmp_path / "lock"):
        pass
