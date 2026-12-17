from types import SimpleNamespace

from colab_bridge import health
from colab_bridge.health import Check
from colab_bridge.ui import views


def by_name(checks):
    return {c.name: c for c in checks}


async def test_health_with_no_gpu(make_ctrl):
    ctrl = make_ctrl()
    checks = by_name(await health.collect(ctrl))
    assert checks["GPU machine"].level == "off"
    assert checks["Heartbeat"].level == "off" and checks["Dead-man's switch"].level == "off"
    assert checks["Local API"].level == "bad"  # nothing listening in this test
    assert "Google sign-in" not in checks  # only for the real Colab backend


async def test_health_while_running(make_ctrl):
    ctrl = make_ctrl(deadman_minutes=10)
    ctrl.proxy_url = "http://127.0.0.1:11434"
    await ctrl.start_runtime("L4")
    checks = by_name(await health.collect(ctrl))
    assert checks["GPU machine"].level == "ok" and "NVIDIA L4" in checks["GPU machine"].value
    assert checks["Ollama"].value.startswith("version ")
    assert checks["Connection"].value == "direct"
    assert checks["Heartbeat"].value == "none yet"
    assert checks["Local API"].level == "ok"

    await ctrl.heartbeat.tick()
    at = ctrl.heartbeat.last_ok
    checks = by_name(await health.collect(ctrl, now=at + 125))
    assert checks["Heartbeat"].value == "2 min 05 s ago"
    assert checks["Dead-man's switch"].value == "7:55 left" and checks["Dead-man's switch"].level == "ok"
    late = by_name(await health.collect(ctrl, now=at + 601))
    assert late["Dead-man's switch"].value == "due now" and late["Dead-man's switch"].level == "bad"


async def test_health_counts_failed_heartbeats(make_ctrl):
    ctrl = make_ctrl()
    await ctrl.start_runtime("L4")
    await ctrl.heartbeat.tick()

    async def broken(handle):
        raise ConnectionError("tunnel down")

    ctrl.backend.heartbeat = broken
    for _ in range(3):
        await ctrl.heartbeat.tick()
    hb = by_name(await health.collect(ctrl))["Heartbeat"]
    assert hb.level == "bad" and "3 failed in a row: tunnel down" in hb.note


async def test_health_shows_the_tunnel(make_ctrl):
    ctrl = make_ctrl()
    await ctrl.start_runtime("L4")
    ctrl.runtime.handle.extra["tunnel"] = SimpleNamespace(alive=False, port=40123, reconnects=2)
    conn = by_name(await health.collect(ctrl))["Connection"]
    assert conn.level == "bad" and "down on 127.0.0.1:40123" in conn.value and "Reopened 2 times" in conn.note


def test_health_html_escapes_and_summarises():
    html = views.health_html([Check("Ollama", "ok", "<b>x</b>"), Check("Heartbeat", "bad", "late", "a & b")])
    assert "&lt;b&gt;x&lt;/b&gt;" in html and "a &amp; b" in html and "1 problem" in html
    assert "All good" in views.health_html([Check("A", "ok", "fine")])
