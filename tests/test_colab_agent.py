"""Run the VM agent here, with a fake ``ollama`` and a fake Colab API, to check what it does.

The agent normally runs only on a Colab VM, so without this its first test would be a paid run.
Paths and URLs are swapped for local ones; everything else is the shipped script.
"""

import json
import os
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from colab_bridge.backends.colab_agent import AGENT, REMOTE_DIR

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="uses a shell-script stand-in for ollama")

FAKE_OLLAMA = r'''#!{python}
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = {{"/api/version": {{"version": "9.9.9"}}, "/api/ps": {{"models": [{{"name": "qwen3:8b"}}]}}}}.get(self.path, {{}})
        data = json.dumps(body).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers()
        self.wfile.write(data)
    def log_message(self, *a): pass
HTTPServer(("127.0.0.1", {port}), H).serve_forever()
'''


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Recorder(BaseHTTPRequestHandler):
    calls: list[tuple[str, str, dict]] = []

    def do_DELETE(self):
        Recorder.calls.append(("DELETE", self.path, dict(self.headers)))
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *a):
        pass


def test_agent_starts_ollama_writes_metrics_and_fires_the_deadman(tmp_path):
    base, bin_dir = tmp_path / "gc_labs", tmp_path / "bin"
    base.mkdir()
    bin_dir.mkdir()
    ollama_port = free_port()
    fake = bin_dir / "ollama"
    fake.write_text(FAKE_OLLAMA.format(python=sys.executable, port=ollama_port))
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)

    api = HTTPServer(("127.0.0.1", 0), Recorder)
    threading.Thread(target=api.serve_forever, daemon=True).start()
    Recorder.calls = []

    (base / "config.json").write_text(json.dumps({"env": {"OLLAMA_KEEP_ALIVE": "-1"}}))
    (base / "heartbeat.json").write_text(json.dumps({
        "deadman_seconds": 1, "token": "secret-token", "token_expires_at": time.time() + 3600,
        "quota_project": "gc-labs-test", "runtime_name": "runtimes/rt-9"}))

    script = (AGENT.replace(REMOTE_DIR, str(base))
              .replace("http://127.0.0.1:11434", f"http://127.0.0.1:{ollama_port}")
              .replace("https://colaboratory.googleapis.com/v1beta/", f"http://127.0.0.1:{api.server_port}/v1beta/"))
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", NO_PROXY="127.0.0.1",
               no_proxy="127.0.0.1")
    proc = subprocess.Popen([sys.executable, "-c", script], cwd=tmp_path, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        deadline = time.time() + 40
        while time.time() < deadline and not Recorder.calls:
            time.sleep(0.5)
    finally:
        os.killpg(proc.pid, signal.SIGKILL)  # the agent and the ollama it started
        out = proc.communicate(timeout=10)[0]
        api.shutdown()

    assert "AGENT installing" not in out  # ollama is already on PATH: no install
    assert "AGENT READY version=9.9.9" in out
    metrics = json.loads((base / "metrics.json").read_text())
    assert metrics["loaded"] == ["qwen3:8b"] and "ram_total_gb" in metrics
    assert Recorder.calls, out
    method, path, headers = Recorder.calls[0]
    assert path == "/v1beta/runtimes/rt-9?allowMissing=true"
    assert headers["Authorization"] == "Bearer secret-token"
    assert headers["X-Goog-User-Project"] == "gc-labs-test"
    assert "secret-token" not in out  # never printed


def test_switch_still_fires_when_ollama_never_starts(tmp_path):
    """A failed start must not end the agent: the VM has to keep its dead-man's switch."""
    base, bin_dir = tmp_path / "gc_labs", tmp_path / "bin"
    base.mkdir()
    bin_dir.mkdir()
    broken = bin_dir / "ollama"
    broken.write_text("#!/bin/sh\nexit 3\n")
    broken.chmod(broken.stat().st_mode | stat.S_IEXEC)
    api = HTTPServer(("127.0.0.1", 0), Recorder)
    threading.Thread(target=api.serve_forever, daemon=True).start()
    Recorder.calls = []
    (base / "config.json").write_text("{}")
    (base / "heartbeat.json").write_text(json.dumps({
        "deadman_seconds": 1, "token": "t", "token_expires_at": time.time() + 3600,
        "runtime_name": "runtimes/rt-7"}))
    script = (AGENT.replace(REMOTE_DIR, str(base))
              .replace("range(60)", "range(2)")  # don't wait a minute for the broken ollama
              .replace("https://colaboratory.googleapis.com/v1beta/", f"http://127.0.0.1:{api.server_port}/v1beta/"))
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", NO_PROXY="127.0.0.1",
               no_proxy="127.0.0.1")
    proc = subprocess.Popen([sys.executable, "-c", script], cwd=tmp_path, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        deadline = time.time() + 40
        while time.time() < deadline and not Recorder.calls:
            time.sleep(0.5)
        assert proc.poll() is None  # still alive, still guarding
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        out = proc.communicate(timeout=10)[0]
        api.shutdown()
    assert "AGENT FAILED serve" in out
    assert Recorder.calls and Recorder.calls[0][1] == "/v1beta/runtimes/rt-7?allowMissing=true", out
