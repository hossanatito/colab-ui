"""The dashboard server starts, serves Gradio, refuses foreign Host headers and stops cleanly."""

import httpx

from colab_bridge.ui.app import UIServer


async def test_dashboard_serves_and_guards_host(make_ctrl):
    ctrl = make_ctrl()
    server = UIServer(ctrl)
    url = await server.start(port=0)
    try:
        async with httpx.AsyncClient(base_url=url, timeout=20) as c:
            r = await c.get("/")
            assert r.status_code == 200 and "gradio" in r.text.lower()
            cfg = (await c.get("/config")).json()
            labels = {comp.get("props", {}).get("label") for comp in cfg["components"]}
            assert {"GPU type", "Model", "API key", "Steps"} <= labels
            assert "Colab-Ollama Bridge" in r.text
            r = await c.get("/", headers={"Host": "rebind.attacker.example"})
            assert r.status_code == 403
    finally:
        await server.stop()
