"""Setup commands run without a console window, and dropdowns behave as pickers."""

import os
import subprocess
import sys

import gradio as gr
import pytest

from colab_bridge.auth import gcloud_wizard
from colab_bridge.auth.gcloud_wizard import no_window, run_process, stop_process
from colab_bridge.ui.app import build_ui


def test_commands_get_no_window_on_windows_only(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert no_window() == {}
    monkeypatch.setattr(sys, "platform", "win32")
    assert no_window() == {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}


async def test_setup_commands_start_hidden(monkeypatch):
    seen = {}

    class Proc:
        pid, returncode = 4242, None

        def __init__(self):
            async def lines():
                yield b"Updated property [core/project].\n"
            self.stdout = lines()

        async def wait(self):
            self.returncode = 0
            return 0

    async def fake_exec(*argv, **kw):
        seen.update(kw, argv=argv)
        return Proc()

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(gcloud_wizard.asyncio, "create_subprocess_exec", fake_exec)
    out = [line async for line in run_process(["gcloud.cmd", "config", "set", "project", "p"], 5)]
    assert out == ["Updated property [core/project].", "[exit 0]"]
    assert seen["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)


async def test_stopping_a_command_on_windows_ends_what_it_started(monkeypatch):
    calls = []

    class Proc:
        pid, returncode = 4242, None

        def kill(self):
            calls.append("kill")

        async def wait(self):
            return -9

    async def fake_exec(*argv, **kw):
        calls.append((argv, kw.get("creationflags")))
        return Proc()

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(gcloud_wizard.asyncio, "create_subprocess_exec", fake_exec)
    await stop_process(Proc())
    assert calls[0] == (("taskkill", "/T", "/F", "/PID", "4242"), getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    assert calls[1] == "kill"


async def test_a_command_that_runs_too_long_is_stopped():
    argv = [sys.executable, "-c", "import time; print('waiting', flush=True); time.sleep(30)"]
    out = [line async for line in run_process(argv, 1.5)]
    assert out == ["waiting", "[timed out]", "[exit -1]"]


async def test_a_command_is_stopped_when_the_page_stops_reading():
    argv = [sys.executable, "-c", "import os, time; print(os.getpid(), flush=True); time.sleep(30)"]
    gen = run_process(argv, 30)
    pid = int(await gen.__anext__())
    await gen.aclose()
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout  # noqa: ASYNC221
        assert str(pid) not in out
    else:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_no_dropdown_can_be_typed_into(make_ctrl):
    with build_ui(make_ctrl()) as demo:
        pass
    dropdowns = {b.label: b for b in demo.blocks.values() if isinstance(b, gr.Dropdown)}
    assert {"Model", "GPU", "Thinking", "Context length", "App", "System prompt preset"} <= set(dropdowns)
    for label, dd in dropdowns.items():
        assert dd.get_config()["filterable"] is False, label
    # The model picker still holds a tag outside its list (a pinned chat's model, one from GPUs & Models).
    assert dropdowns["Model"].get_config()["allow_custom_value"] is True


def test_confirmations_use_the_app_dialog_not_the_browser(make_ctrl):
    from colab_bridge.ui.theme import HEAD, ask_js

    assert "window.cbAsk" in HEAD and "textContent" in HEAD and "innerHTML = '<div" in HEAD
    js = ask_js("tid, q, ok", '"Delete?"', '"Gone for good."', '"Delete"')
    assert js == ('async (tid, q, ok) => {  return [tid, q, await window.cbAsk({title: "Delete?", '
                  'text: "Gone for good.", ok: "Delete"})]; }')
    with build_ui(make_ctrl()) as demo:
        pass
    scripts = [fn.js for fn in demo.fns.values() if getattr(fn, "js", None)]
    assert not any("confirm(" in s for s in scripts)
    asks = [s for s in scripts if "cbAsk" in s]
    # delete one chat, delete chosen chats, delete all chats, empty the Drive cache, sign out, new API key
    assert len(asks) == 6
