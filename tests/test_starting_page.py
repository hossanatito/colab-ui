"""The dashboard port answers at once with a starting page, then hands over to the dashboard."""

import contextlib
import subprocess
import sys

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route

from colab_bridge.ui.server import STATUS_PATH, DashboardServer

HTML = {"Accept": "text/html,application/xhtml+xml"}


def _app(events: list[str]) -> Starlette:
    @contextlib.asynccontextmanager
    async def lifespan(app):
        events.append("startup")
        yield
        events.append("shutdown")

    async def home(request):
        return PlainTextResponse("the dashboard")

    return Starlette(routes=[Route("/", home)], lifespan=lifespan)


async def test_starting_page_then_dashboard():
    events: list[str] = []
    front = DashboardServer("127.0.0.1", 0)
    url = await front.open(port=0)
    try:
        async with httpx.AsyncClient(base_url=url, timeout=10) as c:
            front.set_stage("Checking <Colab>")
            r = await c.get("/", headers=HTML)
            assert r.status_code == 200 and "is starting" in r.text
            assert "Checking &lt;Colab&gt;" in r.text and "<Colab>" not in r.text  # stage text is escaped
            assert r.headers["cache-control"] == "no-store"  # never cached in place of the dashboard
            assert (await c.get(STATUS_PATH)).json() == {"ready": False, "stage": "Checking <Colab>"}
            assert (await c.post("/gradio_api/queue/join")).status_code == 503  # API calls: try again
            assert (await c.get("/cb-static/mark.png")).content[:4] == b"\x89PNG"  # its icon and font
            assert (await c.get("/", headers={**HTML, "Host": "rebind.attacker.example"})).status_code == 403
            assert (await c.get(STATUS_PATH, headers={"Host": "rebind.attacker.example"})).status_code == 403

            await front.attach(_app(events))
            assert events == ["startup"]  # the dashboard's own start-up ran (Gradio starts its queue there)
            assert (await c.get(STATUS_PATH)).json()["ready"] is True
            assert (await c.get("/", headers=HTML)).text == "the dashboard"
    finally:
        await front.close()
    assert events == ["startup", "shutdown"]


async def test_closing_before_the_dashboard_is_attached():
    front = DashboardServer("127.0.0.1", 0)
    url = await front.open(port=0)
    await front.close()
    async with httpx.AsyncClient(timeout=2) as c:
        # Refused, or on Windows often a timeout (it retries a refused loopback connect for ~2 s).
        with pytest.raises((httpx.ConnectError, httpx.ConnectTimeout)):
            await c.get(url)


def test_starting_page_module_does_not_import_gradio():
    """The point of it is to be up before Gradio's slow import."""
    code = "import sys, colab_bridge.ui.server; print('gradio' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
