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
            assert {"GPU", "Model", "API key", "Steps"} <= labels
            assert "GC-Labs" in r.text
            assert (await c.get("/cb-static/favicon.png")).content[:4] == b"\x89PNG"
            # fonts come from the app itself, never from Google
            assert "figtree-latin.woff2" in r.text and "fonts.googleapis.com" not in r.text
            font = await c.get("/cb-static/fonts/figtree-latin.woff2")
            assert font.status_code == 200 and font.content[:4] == b"wOF2"
            css = (await c.get("/theme.css")).text
            assert "Figtree" in css and "#b65a2c" in css
            r = await c.get("/", headers={"Host": "rebind.attacker.example"})
            assert r.status_code == 403
            assert (await c.get("/", headers={"Host": "[::1"})).status_code == 403  # malformed: refused, no 500
        await _check_headers_and_framing(url)
    finally:
        await server.stop()


async def _check_headers_and_framing(url: str) -> None:
    async with httpx.AsyncClient(base_url=url, timeout=20) as c:
        r = await c.get("/")
        assert r.headers["x-frame-options"] == "DENY"
        assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
        assert r.headers["x-content-type-options"] == "nosniff" and r.headers["referrer-policy"] == "no-referrer"
        assert (await c.get("/theme.css")).headers["x-frame-options"] == "DENY"  # every response, not just pages
        # A page on another site can't load the dashboard in a frame, even in a browser that ignores the headers.
        framed = {"Sec-Fetch-Dest": "iframe", "Sec-Fetch-Site": "cross-site"}
        assert (await c.get("/", headers=framed)).status_code == 403
        assert (await c.get("/", headers={**framed, "Sec-Fetch-Site": "same-origin"})).status_code == 200


def test_errors_shown_in_the_dashboard_are_escaped():
    from colab_bridge.ui import views

    e = views.err('<img src=x onerror="alert(1)"> & more')
    assert "<img" not in e.message and "&lt;img" in e.message and "&amp; more" in e.message
