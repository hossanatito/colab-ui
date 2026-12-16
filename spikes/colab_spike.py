"""Phase 0 feasibility spike: prove the risky parts on a real Colab runtime.

Run it on your Windows PC (see spikes/README.md for the one-time Google setup):

    uv run python spikes/colab_spike.py --free-only    # stage 1: sign-in + account checks, costs nothing
    uv run python spikes/colab_spike.py                # stage 2: full test, about 1-1.5 compute units

Stage 2 creates ONE small runtime (T4 by default) and ALWAYS deletes it:
on success, on any error, on Ctrl+C, and unconditionally after --max-minutes
(default 25). If the script itself is killed, run with --cleanup.

Results go to spike_report.json (secrets and your email are redacted).
Send that file back so the transport and dead-man's-switch design can be chosen.

Checks
  S1  fastcolab + dependencies work on this OS
  S2  Google sign-in (gcloud application-default credentials) reaches the Colab API
  S2b a token can be narrowed to the colaboratory scope only
  S3  eligible GPUs (runtimespecs.list) and live balance / burn rate (/tun/m/ccu-info)
  S4  provision -> install Ollama -> run it inside a busy kernel cell -> pull a tiny model
  S5a transport A: HTTP via connectionInfo.url + /proxy/11434/
  S5b transport B: SSH over wss://<runtime>/colab/ssh with a local port forward
  S5c transport C: relay through the Jupyter kernel
  S6  proxy-token refresh while a reply is streaming
  S7  dead-man's switch: the VM deletes itself when heartbeats stop
  S8  runtime is gone afterwards (runtimes.list)
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import platform
import re
import socket
import sys
import time
import traceback
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

COLAB_SCOPE = "https://www.googleapis.com/auth/colaboratory"
EMAIL_SCOPE = "https://www.googleapis.com/auth/userinfo.email"
COLAB_API = "https://colaboratory.googleapis.com/v1beta"
PROXY_HEADER = "X-Colab-Runtime-Proxy-Token"
REMOTE_DIR = "content/bridge_spike"  # relative, as the Jupyter contents API wants it
APPROX_UNITS_PER_HOUR = {"CPU": 0.4, "T4": 2.0, "L4": 3.0, "G4": 7.8, "A100": 11.0, "H100": 18.0}
CHEAP_ORDER = ["T4", "L4", "G4", "A100", "H100"]

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def redact(text: str) -> str:
    from colab_bridge.logging_setup import redact as redact_secrets

    text = redact_secrets(text)
    text = re.sub(r"(colab-runtime-proxy-token=)[^&\s'\"]+", r"\1[REDACTED]", text)
    return EMAIL_RE.sub("[email]", text)


def say(msg: str = "") -> None:
    print(redact(msg), flush=True)


# ---------------------------------------------------------------------------------------------- report
@dataclass
class Check:
    id: str
    name: str
    status: str = "skipped"  # pass | fail | skipped | info
    detail: str = ""
    seconds: float = 0.0
    data: dict[str, Any] = field(default_factory=dict)


class Report:
    def __init__(self, path: Path, args: argparse.Namespace):
        self.path = path
        self.started = time.time()
        self.checks: dict[str, Check] = {}
        self.meta: dict[str, Any] = {
            "python": sys.version.split()[0], "os": platform.platform(), "machine": platform.machine(),
            "args": {k: v for k, v in vars(args).items() if k != "yes"},
            "started": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        }

    @contextlib.asynccontextmanager
    async def check(self, cid: str, name: str, *, critical: bool = False) -> AsyncIterator[Check]:
        c = self.checks.setdefault(cid, Check(cid, name))
        say(f"\n[{cid}] {name} ...")
        t0 = time.monotonic()
        try:
            yield c
            if c.status == "skipped":
                c.status = "pass"
        except Exception as exc:  # record, then decide whether to keep going
            c.status = "fail"
            c.detail = (c.detail + " | " if c.detail else "") + f"{type(exc).__name__}: {exc}"
            c.data["traceback"] = traceback.format_exc(limit=6)
            if critical:
                raise
        finally:
            c.seconds = round(time.monotonic() - t0, 2)
            say(f"[{cid}] {c.status.upper()} ({c.seconds}s) {c.detail}")
            self.save()

    def skip(self, cid: str, name: str, why: str) -> None:
        self.checks[cid] = Check(cid, name, "skipped", why)

    def save(self) -> None:
        retries = {"retries": list(RETRIES)} if RETRIES else {}
        body = {"meta": {**self.meta, **retries, "elapsed_s": round(time.time() - self.started, 1)},
                "checks": [asdict(c) for c in self.checks.values()]}
        self.path.write_text(redact(json.dumps(body, indent=2, default=str)), encoding="utf-8")

    def summary(self) -> None:
        say("\n" + "=" * 78)
        for c in self.checks.values():
            say(f"  {c.id:4} {c.status.upper():8} {c.name}")
            if c.status == "fail" and c.detail:
                say(f"       -> {c.detail[:200]}")
        say("=" * 78)
        say(f"Report written to {self.path}  (please send it back)")


class SpikeAbort(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------- auth
def load_credentials() -> tuple[Any, str | None]:
    import google.auth
    from google.auth.transport.requests import Request

    creds, project = google.auth.default(scopes=[COLAB_SCOPE, EMAIL_SCOPE])
    creds.refresh(Request())
    return creds, getattr(creds, "quota_project_id", None) or project


async def token_scopes(token: str) -> list[str]:
    import httpx

    async with httpx.AsyncClient(timeout=20) as c:
        r = await c.get("https://oauth2.googleapis.com/tokeninfo", params={"access_token": token})
        r.raise_for_status()
        return sorted(r.json().get("scope", "").split())


def downscoped_token(creds: Any) -> str:
    """Mint an access token limited to the colaboratory scope from the same refresh token."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    narrow = Credentials(token=None, refresh_token=creds.refresh_token, client_id=creds.client_id,
                         client_secret=creds.client_secret, token_uri=creds.token_uri, scopes=[COLAB_SCOPE])
    narrow.refresh(Request())
    return narrow.token


DISCOVERY_URL = "https://colaboratory.googleapis.com/$discovery/rest?version=v1beta"
API_HINTS = {
    "SERVICE_DISABLED": "The Colab API is off in project {project}. Run:\n"
                        "    gcloud services enable colaboratory.googleapis.com --project {project}\n"
                        "  then wait 2 minutes and run this script again.",
    "USER_PROJECT_DENIED": "Your account can't bill API calls to project {project}. Check the quota project:\n"
                           "    gcloud auth application-default set-quota-project <your gc-labs project id>",
    "CONSUMER_INVALID": "Project {project} doesn't exist or was deleted. Set the right one:\n"
                        "    gcloud auth application-default set-quota-project <your gc-labs project id>",
    "ACCESS_TOKEN_SCOPE_INSUFFICIENT": "The sign-in lacks the Colab scope: redo the application-default login step.",
    "ACCESS_DENIED": "Google refused this account or project access to the Colab API. The report now\n"
                     "  records which (account kind, project, API state): send it back.",
}


async def connect_colab(creds: Any) -> Any:
    """fastcolab's ``Colab.connect`` without its one failing request.

    ``Colab.connect`` downloads the API's discovery documents with the sign-in and the quota project
    attached, and Google refuses that combination (403 ACCESS_DENIED) even though the documents are
    public and real API calls with the same credentials work. So fetch the documents anonymously and
    hand them over; every API call still carries the sign-in and quota project.
    """
    import httpx
    from fastcolab import Colab
    from fastcolab.core import COLAB_V1_URL, COLAB_V1BETA_URL
    from fastgws.core import GWSApi

    async with httpx.AsyncClient(timeout=30) as c:
        docs = []
        for url in (COLAB_V1BETA_URL, COLAB_V1_URL):
            r = await c.get(url)
            r.raise_for_status()
            docs.append(r.json())
    v1b, v1 = (GWSApi(service=d.get("name"), version=d.get("version"), creds=creds, doc=d) for d in docs)
    return Colab(v1b, v1, creds=creds, drive=None)


def _error_of(r: Any) -> dict[str, Any]:
    """Google's error as {error, message, reason, metadata}; empty when the call worked."""
    if r.status_code < 400:
        return {}
    try:
        err = r.json().get("error", {})
    except ValueError:
        return {"message": r.text[:300]}
    if not isinstance(err, dict):
        return {"message": str(err)[:300]}
    info = next((d for d in err.get("details") or [] if str(d.get("@type", "")).endswith("ErrorInfo")), {})
    return {k: v for k, v in {"error": err.get("status"), "message": err.get("message"),
                              "reason": info.get("reason"), "metadata": info.get("metadata")}.items() if v}


async def probe_api(creds: Any, quota_project: str | None) -> dict[str, Any]:
    """Ask Google directly, one variable at a time, so a refusal says which part is wrong.

    Records status codes and Google's error reasons only: no tokens, no email address.
    """
    import httpx

    out: dict[str, Any] = {"quota_project": quota_project}
    bearer = {"Authorization": f"Bearer {creds.token}"}
    billed = {**bearer, "x-goog-user-project": quota_project} if quota_project else bearer
    sub = "https://colaboratory.googleapis.com/v1beta/subscription"
    calls = {
        "discovery_anonymous": (DISCOVERY_URL, {}),
        "discovery_signed_in": (DISCOVERY_URL, billed),
        "discovery_no_quota_project": (DISCOVERY_URL, bearer),
        "subscription_signed_in": (sub, billed),
        "subscription_no_quota_project": (sub, bearer),
    }
    if quota_project:
        calls["colab_api_state_in_project"] = (
            f"https://serviceusage.googleapis.com/v1/projects/{quota_project}/services/colaboratory.googleapis.com",
            billed)
        calls["project_parent"] = (f"https://cloudresourcemanager.googleapis.com/v3/projects/{quota_project}", billed)
    async with httpx.AsyncClient(timeout=20) as c:
        for name, (url, headers) in calls.items():
            try:
                r = await c.get(url, headers=headers)
            except httpx.HTTPError as exc:
                out[name] = {"error": type(exc).__name__}
                continue
            row: dict[str, Any] = {"status": r.status_code, **_error_of(r)}
            if r.status_code < 400:
                body = r.json() if "json" in r.headers.get("content-type", "") else {}
                if name.startswith("subscription"):
                    row["tier"] = body.get("tier")
                elif name == "colab_api_state_in_project":
                    row["state"] = body.get("state")
                elif name == "project_parent":  # inside a company's organisation, or a personal project?
                    row["parent_type"] = str(body.get("parent", "none")).split("/")[0]
            out[name] = row
        try:  # personal Google account or a company/school one? Only the kind is kept, not the address.
            r = await c.get("https://oauth2.googleapis.com/tokeninfo", params={"access_token": creds.token})
            email = r.json().get("email", "")
            out["account_kind"] = ("personal (gmail.com)" if email.lower().endswith(("@gmail.com", "@googlemail.com"))
                                   else "organisation domain" if email else "unknown")
        except (httpx.HTTPError, ValueError):
            out["account_kind"] = "unknown"
    main = out["subscription_signed_in"]  # a real API call decides; the discovery rows are context
    out["signed_in_status"] = main.get("status", 0)
    out["error_reason"], out["error_message"] = main.get("reason") or main.get("error"), main.get("message")
    return out


# ---------------------------------------------------------------------------------------------- streaming
@dataclass
class StreamStats:
    ok: bool = False
    ttft_ms: float | None = None
    chunks: int = 0
    total_s: float = 0.0
    eval_count: int | None = None
    tok_per_s: float | None = None
    buffered: bool | None = None  # True if the tokens arrived in a burst, not as Ollama produced them
    text_preview: str = ""
    error: str = ""
    headers_s: float | None = None  # request sent -> response headers (tunnel + model load)
    span_s: float | None = None  # first token -> last token, as received here
    thinking_chunks: int = 0  # thinking models (qwen3) put tokens in message.thinking
    load_s: float | None = None  # Ollama's own timings from the final message
    prompt_s: float | None = None
    eval_s: float | None = None


def chat_body(model: str, prompt: str, num_predict: int) -> dict[str, Any]:
    return {"model": model, "stream": True, "messages": [{"role": "user", "content": prompt}],
            "options": {"num_predict": num_predict, "temperature": 0}}


async def measure_ndjson(lines: AsyncIterator[str], on_first: Callable[[], Awaitable[None]] | None = None
                         ) -> StreamStats:
    st, t0, arrivals, text = StreamStats(), time.monotonic(), [], []
    async for line in lines:
        line = line.strip()
        if not line:
            continue
        now = time.monotonic()
        msg = json.loads(line)
        if "error" in msg:
            st.error = str(msg["error"])
            break
        m = msg.get("message") or {}
        thought = m.get("thinking", "")
        piece = m.get("content", "") or msg.get("response", "") or thought
        if thought:
            st.thinking_chunks += 1
        if piece and st.ttft_ms is None:
            st.ttft_ms = round((now - t0) * 1000, 1)
            if on_first is not None:
                await on_first()
        if piece:
            arrivals.append(now)
            text.append(piece)
        if msg.get("done"):
            st.eval_count = msg.get("eval_count")
            if msg.get("eval_duration"):
                st.tok_per_s = round(msg["eval_count"] / (msg["eval_duration"] / 1e9), 1)
            for key, field_ in (("load_duration", "load_s"), ("prompt_eval_duration", "prompt_s"),
                                ("eval_duration", "eval_s")):
                if msg.get(key):
                    setattr(st, field_, round(msg[key] / 1e9, 2))
            st.ok = True
    st.chunks, st.total_s = len(arrivals), round(time.monotonic() - t0, 2)
    if len(arrivals) >= 5:
        span = arrivals[-1] - arrivals[0]
        st.span_s = round(span, 2)
        # Streaming means tokens arrive about as fast as Ollama makes them: compare with its own timing.
        st.buffered = span < 0.3 * st.eval_s if st.eval_s and st.eval_s > 0.5 else span < 0.05
    st.text_preview = "".join(text)[:120]
    return st


async def stream_via_http(base_url: str, headers: dict[str, str], model: str, prompt: str, num_predict: int,
                          on_first: Callable[[], Awaitable[None]] | None = None) -> StreamStats:
    import httpx

    async with httpx.AsyncClient(base_url=base_url, headers=headers, timeout=httpx.Timeout(300, connect=30)) as c:
        t0 = time.monotonic()
        async with c.stream("POST", "/api/chat", json=chat_body(model, prompt, num_predict)) as r:
            headers_s = round(time.monotonic() - t0, 2)
            if r.status_code != 200:
                body = (await r.aread()).decode(errors="replace")[:300]
                return StreamStats(error=f"HTTP {r.status_code}: {body}", headers_s=headers_s)
            st = await measure_ndjson(r.aiter_lines(), on_first)
            st.headers_s = headers_s
            return st


# ---------------------------------------------------------------------------------------------- remote code
SUPERVISOR = r'''
import json, os, subprocess, threading, time, urllib.request
BASE = "/content/bridge_spike"
ENV = dict(os.environ, OLLAMA_FLASH_ATTENTION="1", OLLAMA_KV_CACHE_TYPE="q8_0", OLLAMA_KEEP_ALIVE="-1",
           OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_HOST="127.0.0.1:11434")

def start():
    log = open(BASE + "/ollama.log", "ab")
    return subprocess.Popen(["ollama", "serve"], env=ENV, stdout=log, stderr=subprocess.STDOUT)

def fire(cfg):
    mode = cfg.get("mode", "delete")
    print(f"deadman firing: mode={mode}", flush=True)
    if mode == "delete":
        headers = {"Authorization": "Bearer " + cfg["token"]}
        if cfg.get("quota_project"):
            headers["X-Goog-User-Project"] = cfg["quota_project"]
        url = "https://colaboratory.googleapis.com/v1beta/" + cfg["runtime_name"] + "?allowMissing=true"
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, method="DELETE", headers=headers), timeout=30)
            print("deadman DELETE status", r.status, flush=True)
        except Exception as e:
            body = e.read()[:300] if hasattr(e, "read") else b""
            print("deadman DELETE failed", repr(e), body, flush=True)
    elif mode == "unassign":
        try:
            from google.colab import runtime
            t = threading.Thread(target=runtime.unassign, daemon=True)
            t.start()
            t.join(30)
            print("deadman unassign: still waiting after 30s =", t.is_alive(), flush=True)
        except Exception as e:
            print("deadman unassign failed", repr(e), flush=True)

proc = start()
print("ollama serve pid", proc.pid, flush=True)
armed_id = None
while True:
    time.sleep(5)
    if proc.poll() is not None:
        print("ollama exited with", proc.returncode, "- restarting", flush=True)
        proc = start()
    try:
        cfg = json.load(open(BASE + "/deadman.json"))
    except Exception:
        continue
    secs = cfg.get("deadman_seconds", 0)
    if not secs or cfg.get("arm_id") == armed_id:
        continue
    try:
        age = time.time() - os.path.getmtime(BASE + "/heartbeat")
    except OSError:
        age = 0
    if age > secs:
        print(f"deadman: no heartbeat for {age:.0f}s (limit {secs}s)", flush=True)
        armed_id = cfg.get("arm_id")
        fire(cfg)
'''

INSTALL = r'''
import subprocess, time
t0 = time.time()
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(f"$ {cmd[:80]} -> {r.returncode}")
    if r.returncode:
        print(r.stdout[-1500:], r.stderr[-1500:])
    return r.returncode
sh("apt-get -qq update >/dev/null 2>&1; DEBIAN_FRONTEND=noninteractive apt-get -qq install -y zstd >/dev/null 2>&1")
rc = sh("curl -fsSL https://ollama.com/install.sh | sh")
print("INSTALL_RC", rc, "INSTALL_SECONDS", round(time.time() - t0, 1))
print(subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout.strip())
'''

GPU_INFO = r'''
import json, os, subprocess
info = {}
try:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.strip()
    if out:
        name, total, used, drv = [x.strip() for x in out.split(",")]
        info.update(gpu=name, vram_total_mib=int(total), vram_used_mib=int(used), driver=drv)
except Exception as e:
    info["gpu_error"] = repr(e)
mem = dict(line.split(":", 1) for line in open("/proc/meminfo").read().splitlines() if ":" in line)
info["ram_total_gb"] = round(int(mem["MemTotal"].split()[0]) / 1e6, 1)
info["cpus"] = os.cpu_count()
st = os.statvfs("/content")
info["disk_free_gb"] = round(st.f_bavail * st.f_frsize / 1e9, 1)
print("GPU_INFO " + json.dumps(info))
'''


def relay_code(model: str, prompt: str, num_predict: int) -> str:
    body = json.dumps(chat_body(model, prompt, num_predict))
    return (
        "import sys, urllib.request\n"
        f"req = urllib.request.Request('http://127.0.0.1:11434/api/chat', data={body!r}.encode(), "
        "headers={'Content-Type': 'application/json'})\n"
        "with urllib.request.urlopen(req, timeout=300) as r:\n"
        "    for line in r:\n"
        "        sys.stdout.write(line.decode()); sys.stdout.flush()\n"
    )


def outs_text(outs: list[dict[str, Any]]) -> str:
    from fastcolab import outs_text as _outs_text

    return _outs_text(outs)


async def remote_exec(rt: Any, code: str, timeout: float) -> str:
    return outs_text(await rt.exec(code, timeout=timeout))


# ---------------------------------------------------------------------------------------------- SSH tunnel
RETRY_ERRORS = ("ReadTimeout", "ConnectTimeout", "WriteTimeout", "PoolTimeout", "RemoteProtocolError",
                "ConnectError", "ReadError")


def is_transient(exc: BaseException) -> bool:
    """A Colab/Jupyter call that's worth repeating: a timeout or dropped connection, or one marked retryable."""
    return bool(getattr(exc, "retryable", False)) or any(n in f"{type(exc).__name__} {exc!r}" for n in RETRY_ERRORS)


async def upload(rt: Any, data: str, path: str, attempts: int = 4) -> None:
    """``rt.upload`` with retries: Colab's file service sometimes times out (seen in run 2)."""
    for i in range(attempts):
        try:
            await rt.upload(data, path)
            return
        except Exception as exc:
            if i == attempts - 1 or not is_transient(exc):
                raise
            RETRIES.append(f"upload {path.rsplit('/', 1)[-1]}: {type(exc).__name__}")
            say(f"  (Colab file service timed out; retrying in {2 ** (i + 1)} s)")
            await asyncio.sleep(2 ** (i + 1))


RETRIES: list[str] = []  # recorded in the report: how often Colab needed a second try


async def read_remote(rt: Any, path: str, attempts: int = 4) -> str | None:
    """A file's text on the runtime, or None if it doesn't exist yet. Retries dropped connections."""
    for i in range(attempts):
        try:
            return (await rt.download(path)).decode("utf-8", errors="replace")
        except FileNotFoundError:
            return None
        except Exception as exc:
            if i == attempts - 1 or not is_transient(exc):
                raise
            RETRIES.append(f"read {path.rsplit('/', 1)[-1]}: {type(exc).__name__}")
            await asyncio.sleep(2 ** (i + 1))
    return None


async def launch_job(rt: Any, code: str, log: str, exit_file: str, name: str) -> Any:
    """``rt.launch`` that survives a dropped connection without starting the job twice.

    Returns the job handle, or None when the connection dropped after the job had already started
    (its log file exists): the job runs, but we can't ask its kernel for its state.
    """
    for i in range(3):
        try:
            return await rt.launch(code, log=log, exit_file=exit_file)
        except Exception as exc:
            if not is_transient(exc):
                raise
            RETRIES.append(f"launch {name}: {type(exc).__name__}")
            await asyncio.sleep(3)
            if await read_remote(rt, log) is not None:
                return None  # it started before the connection dropped: don't start it twice
            if i == 2:
                raise
    return None


async def run_detached(rt: Any, code: str, name: str, timeout: float) -> str:
    """Run ``code`` on the runtime so that a dropped connection can't interrupt it (seen in run 3).

    The job runs in its own kernel and prints to a log file; we follow the file over plain HTTP,
    which is safe to retry, until the job's last line appears. Returns the log text.
    """
    log, exit_file = f"{REMOTE_DIR}/{name}.log", f"{REMOTE_DIR}/{name}.exit"
    wrapped = (f"try:\n    exec({code!r}, {{'__name__': '__main__'}})\n"
               "finally:\n    print('JOB_FINISHED', flush=True)\n")
    await launch_job(rt, wrapped, log, exit_file, name)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        text = await read_remote(rt, log)
        if text and "JOB_FINISHED" in text:
            return text.replace("JOB_FINISHED", "").rstrip()
        await asyncio.sleep(2)
    raise TimeoutError(f"{name} didn't finish within {timeout:.0f} s")


async def read_only_exec(rt: Any, code: str, timeout: float, attempts: int = 3) -> str:
    """``remote_exec`` for code that only looks (GPU info, version checks): safe to run again."""
    for i in range(attempts):
        try:
            return await remote_exec(rt, code, timeout)
        except Exception as exc:
            if i == attempts - 1 or not is_transient(exc):
                raise
            RETRIES.append(f"check: {type(exc).__name__}")
            await asyncio.sleep(2 ** (i + 1))
    raise AssertionError("unreachable")


class WSSSHForward:
    """SSH over Colab's wss://<runtime>/colab/ssh, with a local port forwarded to the VM's Ollama.

    asyncssh speaks SSH over one end of a socket pair; the other end is pumped to/from the
    WebSocket. Works the same on Windows (Proactor loop) and Linux.
    """

    def __init__(self, url: str, token: str):
        self.url, self.token = url, token
        self.conn: Any = None
        self.listener: Any = None
        self.ws: Any = None
        self._tasks: list[asyncio.Task[None]] = []

    async def open(self, remote_port: int = 11434) -> int:
        import asyncssh
        from jupyasyncclient.ssh import COLAB_PUBKEY_HEADER, colab_ws_url
        from websockets.asyncio.client import connect

        key = asyncssh.generate_private_key("ssh-ed25519")
        pub = key.export_public_key("openssh").decode().strip()
        ws_url = colab_ws_url(self.url, self.token, mode="proxy")
        self.ws = await connect(ws_url, additional_headers={PROXY_HEADER: self.token, COLAB_PUBKEY_HEADER: pub},
                                compression=None, max_size=None, ping_interval=20, open_timeout=30)
        a, b = socket.socketpair()
        a.setblocking(False)
        b.setblocking(False)
        reader, writer = await asyncio.open_connection(sock=b)

        async def ws_to_sock() -> None:
            try:
                async for frame in self.ws:
                    writer.write(frame if isinstance(frame, bytes) else frame.encode())
                    await writer.drain()
            finally:
                writer.close()

        async def sock_to_ws() -> None:
            while data := await reader.read(65536):
                await self.ws.send(data)
            await self.ws.close()

        self._tasks = [asyncio.create_task(ws_to_sock()), asyncio.create_task(sock_to_ws())]
        # Host-key checking is off: the WebSocket itself is TLS to Google and authenticated by the proxy token.
        self.conn = await asyncio.wait_for(asyncssh.connect(
            "colab", sock=a, username="root", client_keys=[key], known_hosts=None, agent_path=None,
            config=None, keepalive_interval=30), 60)
        self.listener = await self.conn.forward_local_port("127.0.0.1", 0, "127.0.0.1", remote_port)
        return self.listener.get_port()

    async def close(self) -> None:
        if self.listener is not None:
            self.listener.close()
        if self.conn is not None:
            self.conn.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self.conn.wait_closed(), 5)
        if self.ws is not None:
            with contextlib.suppress(Exception):
                await self.ws.close()
        for t in self._tasks:
            t.cancel()


# ---------------------------------------------------------------------------------------------- stages
async def stage_free(report: Report, args: argparse.Namespace) -> tuple[Any, Any, str | None, list[str]]:
    async with report.check("S1", "fastcolab + dependencies import on this OS", critical=True) as c:
        import fastcolab
        import fastcolab.extras  # noqa: F401  (patches usage() onto Colab)
        import google.auth  # noqa: F401
        import jupyasyncclient
        import websockets

        loop = asyncio.get_running_loop()
        c.data = {"fastcolab": getattr(fastcolab, "__version__", "?"),
                  "jupyasyncclient": getattr(jupyasyncclient, "__version__", "?"),
                  "websockets": getattr(websockets, "__version__", "?"),
                  "event_loop": type(loop).__name__}

    async with report.check("S2", "Google sign-in reaches the Colab API", critical=True) as c:
        try:
            creds, quota_project = load_credentials()
        except Exception as exc:
            raise SpikeAbort(f"No usable Google credentials ({exc}). Follow spikes/README.md step 2.") from exc
        scopes = await token_scopes(creds.token)
        c.data.update(scopes=scopes, quota_project_set=bool(quota_project),
                      credential_type=type(creds).__name__)
        if COLAB_SCOPE not in scopes:
            raise SpikeAbort("Token lacks the colaboratory scope; redo the application-default login step")
        if not quota_project:
            c.detail = "WARNING: no quota project; run 'gcloud auth application-default set-quota-project'"
        probe = await probe_api(creds, quota_project)
        c.data["api_probe"] = probe
        if probe["discovery_signed_in"].get("status") != 200:
            say("  Note: Google refuses the API description with the project attached; it's public, so it is\n"
                "  fetched anonymously instead. Real Colab calls still use your sign-in.")
        if probe["signed_in_status"] >= 400 and probe.get("subscription_no_quota_project", {}).get("status") == 200:
            # Colab answers when no project is billed: carry on that way and record it.
            say("  Colab refuses calls billed to the project but answers without one: continuing without it.")
            creds = creds.with_quota_project(None)
            c.detail = "works only WITHOUT a quota project"
        elif probe["signed_in_status"] >= 400:
            reason = probe.get("error_reason") or str(probe["signed_in_status"])
            hint = API_HINTS.get(reason, "Send this report back; Google's message is in api_probe.")
            say(f"  Colab API refused the sign-in: {reason}\n  {probe.get('error_message') or ''}\n  "
                + hint.format(project=quota_project or "(none set)"))
            raise SpikeAbort(f"Colab API refused the sign-in: {reason}")

        colab = await connect_colab(creds)
        tier = await colab.subscription()
        c.data["tier"] = tier
        if tier in ("", "SUBSCRIPTION_TIER_FREE", "SUBSCRIPTION_TIER_UNSPECIFIED"):
            raise SpikeAbort(f"Subscription tier is {tier or 'unknown'}: a paid plan is needed")
        c.detail = (c.detail + " " if c.detail else "") + f"tier={tier}"

    async with report.check("S2b", "Token can be narrowed to colaboratory scope only") as c:
        if not getattr(creds, "refresh_token", None):
            c.status, c.detail = "fail", "credentials have no refresh token (service account or gcloud user token?)"
        else:
            narrow = downscoped_token(creds)
            narrow_scopes = await token_scopes(narrow)
            c.data["narrow_scopes"] = narrow_scopes
            if narrow_scopes != [COLAB_SCOPE]:
                c.status, c.detail = "fail", f"got {narrow_scopes}"

    eligible: list[str] = []
    async with report.check("S3", "Eligible GPUs and live compute-unit balance") as c:
        specs = await colab.specs(eligible_only=False)
        c.data["specs"] = [{"accelerator": s.get("accelerator"), "variant": s.get("variant"),
                            "shape": s.get("shape"), "eligible": s.get("eligible")} for s in specs]
        eligible = sorted({s.get("accelerator") for s in specs if s.get("eligible")})
        c.data["eligible"] = eligible
        try:
            usage = await colab.usage()
            c.data["usage"] = {"balance": usage.balance, "burn_per_hour": usage.rate_hourly,
                               "active_runtimes": usage.assignments_count, "eligible_gpus": usage.eligible_gpus}
            c.detail = f"balance={usage.balance:.1f} units, eligible={eligible}"
        except Exception as exc:
            c.data["usage_error"] = f"{type(exc).__name__}: {exc}"
            c.detail = f"eligible={eligible}; balance endpoint failed (app would fall back to estimates)"
        existing = await colab.runtimes()
        c.data["existing_runtimes"] = len(existing)
    return creds, colab, quota_project, eligible


def pick_gpu(requested: str, eligible: list[str]) -> str:
    if requested.upper() == "CPU":
        return "CPU"
    if requested.lower() != "auto":
        if requested.upper() not in eligible:
            raise SpikeAbort(f"{requested} is not eligible for this account (eligible: {eligible})")
        return requested.upper()
    for gpu in CHEAP_ORDER:
        if gpu in eligible:
            return gpu
    raise SpikeAbort(f"No eligible GPU found (eligible: {eligible})")


async def stage_runtime(report: Report, args: argparse.Namespace, creds: Any, colab: Any,
                        quota_project: str | None, eligible: list[str]) -> None:
    gpu = pick_gpu(args.gpu, eligible)
    rate = APPROX_UNITS_PER_HOUR.get(gpu, 3.0)
    say(f"\nStage 2 will create one {gpu} runtime (~{rate} units/hour) for at most {args.max_minutes} minutes:"
        f" about {rate * args.max_minutes / 60:.1f} compute units worst case, usually less.")
    if not args.yes:
        if input("Type 'yes' to continue: ").strip().lower() != "yes":
            raise SpikeAbort("Cancelled by user before creating a runtime")

    state_file = Path("spike_runtime.json")
    rt = None
    watchdog: asyncio.Task[None] | None = None
    model = args.model
    try:
        async with report.check("S4", f"Provision {gpu}, install + run Ollama in a busy cell, pull {model}",
                                critical=True) as c:
            t0 = time.monotonic()
            rt = await colab.start("cpu" if gpu == "CPU" else gpu.lower(), timeout=600)
            state_file.write_text(json.dumps({"runtime": rt.name}), encoding="utf-8")
            c.data["provision_s"] = round(time.monotonic() - t0, 1)
            c.data["runtime"] = rt.name
            c.data["proxy_token_expires"] = rt.expire_time
            say(f"  runtime {rt.name} ready in {c.data['provision_s']}s; token expires {rt.expire_time}")

            async def kill_at_deadline() -> None:
                await asyncio.sleep(args.max_minutes * 60 - c.data["provision_s"])
                say(f"\n!! {args.max_minutes} minute limit reached: deleting the runtime now.")
                with contextlib.suppress(Exception):
                    await colab.delete(rt.name, allow_missing=True)

            watchdog = asyncio.create_task(kill_at_deadline())

            out = await read_only_exec(rt, GPU_INFO, 60)
            info = json.loads(out.split("GPU_INFO ", 1)[1].splitlines()[0])
            c.data["machine"] = info
            say(f"  machine: {info}")

            t1 = time.monotonic()
            out = await run_detached(rt, INSTALL, "install", 900)
            c.data["install_s"] = round(time.monotonic() - t1, 1)
            c.data["install_output"] = out[-800:]
            if "INSTALL_RC 0" not in out:
                raise RuntimeError(f"Ollama install failed: {out[-400:]}")

            await upload(rt, str(time.time()), f"{REMOTE_DIR}/heartbeat")
            await upload(rt, json.dumps({"deadman_seconds": 0}), f"{REMOTE_DIR}/deadman.json")
            job = await launch_job(rt, SUPERVISOR, f"{REMOTE_DIR}/supervisor.log",
                                   f"{REMOTE_DIR}/supervisor.exit", "supervisor")
            c.data["supervisor_kernel"] = job.kernel_id if job else "unknown (connection dropped at launch)"
            up = False
            for _ in range(30):
                try:
                    out = await remote_exec(rt, "import urllib.request as u\n"
                                            "try: print(u.urlopen('http://127.0.0.1:11434/api/version', timeout=3).read().decode())\n"
                                            "except Exception as e: print('DOWN', e)", 30)
                except Exception as exc:  # a read-only check: safe to simply ask again
                    if not is_transient(exc):
                        raise
                    RETRIES.append(f"ollama check: {type(exc).__name__}")
                    await asyncio.sleep(2)
                    continue
                if '"version"' in out:
                    c.data["ollama_version"] = json.loads(out.strip().splitlines()[-1])["version"]
                    up = True
                    break
                await asyncio.sleep(2)
            if not up:
                raise RuntimeError("ollama serve did not come up; supervisor log: " + (await rt.tail(
                    f"{REMOTE_DIR}/supervisor.log"))[0][-500:])
            state = "unknown"
            if job is not None:
                with contextlib.suppress(Exception):  # informational: a dropped connection mustn't end the run
                    state, _ = await job.status()
            c.data["supervisor_kernel_state"] = state  # 'running' == busy, which is what keeps Colab from reclaiming
            if state not in ("running", "unknown"):
                c.detail = f"WARNING: supervisor kernel state is {state!r}, expected busy"

            t2 = time.monotonic()
            out = await run_detached(rt, "import subprocess\nr = subprocess.run(['ollama', 'pull', "
                                     f"{model!r}], capture_output=True, text=True)\nprint('PULL_RC', r.returncode,"
                                     " r.stderr[-300:])", "pull", 900)
            c.data["pull_s"] = round(time.monotonic() - t2, 1)
            if "PULL_RC 0" not in out:
                raise RuntimeError(f"pull failed: {out[-300:]}")
            c.detail = (c.detail + " " if c.detail else "") + (
                f"provision {c.data['provision_s']}s, install {c.data['install_s']}s, pull {c.data['pull_s']}s")

        prompt, n = "Count from 1 to 40, separated by spaces.", 120
        working: list[str] = []

        # --- A: HTTP through the runtime proxy
        async with report.check("S5a", "Transport A: HTTP via connectionInfo.url + /proxy/11434/") as c:
            import httpx

            attempts = {}
            base_ok = None
            async with httpx.AsyncClient(headers=rt.headers, timeout=30, follow_redirects=False) as hc:
                for path in ("/proxy/11434", "/proxy/absolute/11434"):
                    try:
                        r = await hc.get(f"{rt.url}{path}/api/version")
                        attempts[path] = f"{r.status_code} {r.headers.get('content-type', '')} {r.text[:120]!r}"
                        if r.status_code == 200 and '"version"' in r.text:
                            base_ok = f"{rt.url}{path}"
                            break
                    except Exception as exc:
                        attempts[path] = f"{type(exc).__name__}: {exc}"
            c.data["attempts"] = attempts
            if not base_ok:
                c.status, c.detail = "fail", "no proxy path reached Ollama"
            else:
                st = await stream_via_http(base_ok, rt.headers, model, prompt, n)
                c.data["stream"] = asdict(st)
                if not st.ok:
                    c.status, c.detail = "fail", st.error
                elif st.buffered:
                    c.status, c.detail = "fail", "reply arrived all at once: the proxy buffers streams"
                else:
                    c.detail = f"TTFT {st.ttft_ms} ms, {st.chunks} chunks, {st.tok_per_s} tok/s"
                    working.append("A")
                    c.data["base_url"] = base_ok.replace(rt.url, "<runtime-url>")

        # --- B: SSH over WebSocket + local port forward
        ssh = WSSSHForward(rt.url, rt.token)
        async with report.check("S5b", "Transport B: SSH over wss://<runtime>/colab/ssh + port forward") as c:
            t0 = time.monotonic()
            port = await ssh.open()
            c.data["connect_s"] = round(time.monotonic() - t0, 2)
            import httpx

            async with httpx.AsyncClient(timeout=120) as hc:  # tunnel alone, before any model work
                t1 = time.monotonic()
                r = await hc.get(f"http://127.0.0.1:{port}/api/version")
                c.data["first_request_s"] = round(time.monotonic() - t1, 2)
                t1 = time.monotonic()
                await hc.get(f"http://127.0.0.1:{port}/api/version")
                c.data["second_request_s"] = round(time.monotonic() - t1, 2)
            st = await stream_via_http(f"http://127.0.0.1:{port}", {}, model, prompt, n)
            c.data["stream"] = asdict(st)
            warm = await stream_via_http(f"http://127.0.0.1:{port}", {}, model, prompt, n)
            c.data["stream_warm"] = asdict(warm)
            if not st.ok:
                c.status, c.detail = "fail", st.error
            else:
                c.detail = (f"connect {c.data['connect_s']}s, first request {c.data['first_request_s']}s; "
                            f"cold: headers {st.headers_s}s load {st.load_s}s buffered={st.buffered}; "
                            f"warm: TTFT {warm.ttft_ms} ms, {warm.chunks} chunks, buffered={warm.buffered}")
                working.append("B")

        # --- C: relay through the kernel
        async with report.check("S5c", "Transport C: relay through the Jupyter kernel") as c:
            kc = await rt.kernel()
            try:
                async def kernel_lines() -> AsyncIterator[str]:
                    buf = ""
                    async for m in kc.run(relay_code(model, prompt, n), timeout=300):
                        mt = m.get("msg_type") or m.get("header", {}).get("msg_type")
                        if mt == "stream":
                            buf += m["content"]["text"]
                            *done, buf = buf.split("\n")
                            for line in done:
                                yield line
                        elif mt == "error":
                            raise RuntimeError("\n".join(m["content"].get("traceback", []))[-400:])
                    if buf:
                        yield buf

                st = await measure_ndjson(kernel_lines())
            finally:
                await kc.aclose()
            c.data["stream"] = asdict(st)
            if not st.ok:
                c.status, c.detail = "fail", st.error or "no complete reply"
            else:
                c.detail = (f"TTFT {st.ttft_ms} ms, {st.chunks} chunks over {st.span_s}s "
                            f"(Ollama {st.eval_s}s), buffered={st.buffered}")
                working.append("C")

        # --- S6: refresh the proxy token while a reply streams
        async with report.check("S6", "Proxy-token refresh while a reply is streaming") as c:
            if "A" in working:
                base = rt.url + report.checks["S5a"].data["base_url"].replace("<runtime-url>", "")
                old_headers = dict(rt.headers)
                refreshed = {}

                async def refresh() -> None:
                    t = time.monotonic()
                    await rt.refresh()
                    refreshed["s"] = round(time.monotonic() - t, 2)
                    refreshed["token_changed"] = rt.headers != old_headers
                    refreshed["new_expiry"] = rt.expire_time

                st = await stream_via_http(base, old_headers, model, "Count from 1 to 200, separated by spaces.",
                                           400, on_first=refresh)
                c.data.update(transport="A", stream=asdict(st), refresh=refreshed)
                import httpx

                async with httpx.AsyncClient(headers=old_headers, timeout=30) as hc:
                    r = await hc.get(f"{base}/api/version")
                c.data["old_token_after_refresh"] = r.status_code
                c.status = "pass" if st.ok else "fail"
                c.detail = (f"stream survived={st.ok}, token changed={refreshed.get('token_changed')}, "
                            f"old token afterwards -> HTTP {r.status_code}")
            elif "B" in working:
                await rt.refresh()
                st = await stream_via_http(f"http://127.0.0.1:{ssh.listener.get_port()}", {}, model, prompt, n)
                c.data.update(transport="B", stream=asdict(st))
                c.status = "pass" if st.ok else "fail"
                c.detail = f"SSH tunnel still works after token refresh: {st.ok}"
            else:
                c.status, c.detail = "skipped", "no HTTP-style transport worked"
        await ssh.close()
        report.meta["working_transports"] = working

        # --- S7: dead-man's switch
        async with report.check("S7", "Dead-man's switch: VM deletes itself when heartbeats stop") as c:
            if args.skip_deadman:
                c.status, c.detail = "skipped", "--skip-deadman"
            else:
                narrow = downscoped_token(creds)
                limit = 45
                await upload(rt, str(time.time()), f"{REMOTE_DIR}/heartbeat")  # fresh heartbeat, then go quiet
                await upload(rt, json.dumps({"deadman_seconds": limit, "arm_id": 1, "mode": "delete",
                                            "runtime_name": rt.name, "token": narrow,
                                            "quota_project": quota_project}), f"{REMOTE_DIR}/deadman.json")
                say(f"  heartbeats stopped; the VM should delete itself after ~{limit}s. Waiting up to 4 min...")
                gone_after = await wait_gone(colab, rt.name, 240)
                if gone_after is not None:
                    c.detail = f"mode=delete (scoped token): runtime gone {gone_after:.0f}s after last heartbeat"
                    c.data["mechanism"] = "delete"
                else:
                    log = (await rt.tail(f"{REMOTE_DIR}/supervisor.log"))[0]
                    c.data["supervisor_log_delete"] = log[-1200:]
                    say("  self-DELETE did not remove the runtime; trying google.colab runtime.unassign() ...")
                    await upload(rt, json.dumps({"deadman_seconds": 5, "arm_id": 2, "mode": "unassign"}),
                                    f"{REMOTE_DIR}/deadman.json")
                    gone_after = await wait_gone(colab, rt.name, 120)
                    if gone_after is not None:
                        c.detail = "mode=unassign worked (self-DELETE did not)"
                        c.data["mechanism"] = "unassign"
                    else:
                        with contextlib.suppress(Exception):
                            c.data["supervisor_log_unassign"] = (await rt.tail(
                                f"{REMOTE_DIR}/supervisor.log"))[0][-1200:]
                        c.status, c.detail = "fail", "neither self-DELETE nor unassign removed the runtime"
    finally:
        if watchdog is not None:
            watchdog.cancel()
        if rt is not None:
            async with report.check("S8", "Runtime is gone afterwards") as c:
                await colab.delete(rt.name, allow_missing=True)
                remaining = [r.name for r in await colab.runtimes()]
                c.data["still_listed"] = rt.name in remaining
                if rt.name in remaining:
                    c.status, c.detail = "fail", f"{rt.name} still listed! Run: --cleanup"
                else:
                    c.detail = "deleted"
                    state_file.unlink(missing_ok=True)


async def wait_gone(colab: Any, name: str, timeout_s: float) -> float | None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        names = [r.name for r in await colab.runtimes()]
        if name not in names:
            return time.monotonic() - t0
        await asyncio.sleep(10)
    return None


async def cleanup(args: argparse.Namespace) -> int:
    creds, _ = load_credentials()

    colab = await connect_colab(creds)
    runtimes = await colab.runtimes()
    if not runtimes:
        say("No active Colab runtimes. Nothing to clean up.")
        Path("spike_runtime.json").unlink(missing_ok=True)
        return 0
    recorded = None
    with contextlib.suppress(OSError, ValueError):
        recorded = json.loads(Path("spike_runtime.json").read_text())["runtime"]
    for r in runtimes:
        tag = "  <- created by this spike" if r.name == recorded else ""
        say(f"  {r.name}  {r.spec.get('accelerator')}{tag}")
    say("Note: this lists ALL your active Colab runtimes, including any you opened in the browser.")
    if not args.yes and input("Delete all of them? Type 'yes': ").strip().lower() != "yes":
        return 1
    for r in runtimes:
        await colab.delete(r.name, allow_missing=True)
        say(f"  deleted {r.name}")
    Path("spike_runtime.json").unlink(missing_ok=True)
    return 0


async def main(args: argparse.Namespace) -> int:
    if args.cleanup:
        return await cleanup(args)
    report = Report(Path(args.report), args)
    code = 0
    try:
        creds, colab, quota_project, eligible = await stage_free(report, args)
        if args.free_only:
            for cid, name in (("S4", "Provision + Ollama"), ("S5a", "Transport A"), ("S5b", "Transport B"),
                              ("S5c", "Transport C"), ("S6", "Token refresh"), ("S7", "Dead-man's switch")):
                report.skip(cid, name, "--free-only")
        else:
            await stage_runtime(report, args, creds, colab, quota_project, eligible)
    except SpikeAbort as exc:
        say(f"\nStopped: {exc}")
        report.meta["aborted"] = str(exc)
        code = 2
    except Exception as exc:
        say(f"\nStopped on an unexpected error: {type(exc).__name__}: {exc}")
        report.meta["aborted"] = f"{type(exc).__name__}: {exc}"
        code = 1
    finally:
        report.save()
        report.summary()
    return code


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--free-only", action="store_true", help="stage 1 only: sign-in and account checks, no runtime")
    p.add_argument("--gpu", default="auto", help="auto (cheapest eligible), T4, L4, G4, A100, H100 or CPU")
    p.add_argument("--model", default="qwen3:0.6b", help="tiny model to pull for the streaming tests")
    p.add_argument("--max-minutes", type=float, default=25, help="hard limit; the runtime is deleted at this point")
    p.add_argument("--skip-deadman", action="store_true", help="skip S7")
    p.add_argument("--report", default="spike_report.json")
    p.add_argument("--cleanup", action="store_true", help="list and delete leftover runtimes, then exit")
    p.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    return p.parse_args(argv)


if __name__ == "__main__":
    with contextlib.suppress(AttributeError):
        sys.stdout.reconfigure(errors="replace")  # type: ignore[union-attr]
    try:
        sys.exit(asyncio.run(main(parse_args())))
    except KeyboardInterrupt:
        say("\nInterrupted. If a runtime may still exist, run: uv run python spikes/colab_spike.py --cleanup")
        sys.exit(130)
