"""The Drive model-cache job, run for real against a small stand-in for the Drive API."""

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from colab_bridge.backends import colab_cache


class FakeDrive:
    """Enough of Drive v3 for the job: folders, listing, media download with Range, resumable upload, delete,
    quota. ``fail_chunks`` makes that many upload chunks fail with a 503 first."""

    def __init__(self, quota_limit=0, fail_chunks=0):
        self.files: dict[str, dict] = {}
        self.sessions: dict[str, dict] = {}
        self.quota_limit = quota_limit
        self.fail_chunks = fail_chunks
        self.requests: list[str] = []
        self.auth: list[str | None] = []
        self._n = 0
        drive = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body=b"", headers=None):
                self.send_response(code)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _json(self, code, obj, headers=None):
                self._send(code, json.dumps(obj).encode(), {"Content-Type": "application/json", **(headers or {})})

            def _body(self):
                n = int(self.headers.get("Content-Length") or 0)
                return self.rfile.read(n) if n else b""

            def do_GET(self):
                drive.requests.append(f"GET {self.path}")
                drive.auth.append(self.headers.get("X-Goog-User-Project"))
                u = urllib.parse.urlparse(self.path)
                qs = urllib.parse.parse_qs(u.query)
                if u.path.endswith("/about"):
                    used = sum(len(f["data"]) for f in drive.files.values() if "data" in f)
                    return self._json(200, {"storageQuota": {"limit": str(drive.quota_limit) if drive.quota_limit
                                                             else None, "usage": str(used)}})
                if m := re.fullmatch(r"/drive/v3/files/([^/]+)", u.path):
                    f = drive.files.get(m.group(1))
                    if f is None:
                        return self._json(404, {"error": "notFound"})
                    data = f["data"]
                    rng = self.headers.get("Range")
                    if rng:
                        start = int(rng.split("=")[1].split("-")[0])
                        return self._send(206, data[start:])
                    return self._send(200, data)
                query = qs.get("q", [""])[0]
                out = []
                for fid, f in drive.files.items():
                    if (m := re.search(r"name = '((?:[^'\\]|\\.)*)'", query)) and f["name"] != m.group(1).replace(
                            "\\'", "'"):
                        continue
                    if "mimeType" in query and f.get("mimeType") != "application/vnd.google-apps.folder":
                        continue
                    if (m := re.search(r"'([^']+)' in parents", query)) and m.group(1) not in f.get("parents", []):
                        continue
                    out.append({"id": fid, "name": f["name"], **({"size": str(len(f["data"]))} if "data" in f else {})})
                self._json(200, {"files": out})

            def do_POST(self):
                drive.requests.append(f"POST {self.path}")
                meta = json.loads(self._body() or b"{}")
                if self.path.startswith("/upload/"):
                    sid = drive._id()
                    drive.sessions[sid] = {"meta": meta, "data": b"",
                                           "size": int(self.headers["X-Upload-Content-Length"])}
                    host = self.headers["Host"]
                    return self._send(200, b"", {"Location": f"http://{host}/upload/session/{sid}"})
                fid = drive._id()
                drive.files[fid] = {**meta, "parents": meta.get("parents", [])}
                self._json(200, {"id": fid})

            def do_PUT(self):
                drive.requests.append(f"PUT {self.path}")
                sid = self.path.rsplit("/", 1)[1]
                s = drive.sessions[sid]
                body = self._body()
                rng = self.headers["Content-Range"]
                if body:
                    if drive.fail_chunks:
                        drive.fail_chunks -= 1
                        return self._json(503, {"error": "backendError"})
                    start = int(rng.split(" ")[1].split("-")[0])
                    assert start == len(s["data"]), "chunks must arrive in order"
                    s["data"] += body
                if len(s["data"]) >= s["size"]:
                    fid = drive._id()
                    drive.files[fid] = {"name": s["meta"]["name"], "parents": s["meta"]["parents"], "data": s["data"]}
                    return self._json(200, {"id": fid})
                headers = {"Range": f"bytes=0-{len(s['data']) - 1}"} if s["data"] else {}
                self._send(308, b"", headers)

            def do_DELETE(self):
                drive.requests.append(f"DELETE {self.path}")
                drive.files.pop(self.path.rsplit("/", 1)[1], None)
                self._send(204)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def _id(self):
        self._n += 1
        return f"f{self._n}"

    def names(self):
        return sorted(f["name"] for f in self.files.values())

    def close(self):
        self.server.shutdown()


@pytest.fixture
def drive():
    d = FakeDrive()
    yield d
    d.close()


def make_model(models: Path, model="qwen3:8b", seed=b"a", sizes=(300_000, 1_200_000)):
    """An Ollama model folder: blobs plus the manifest that lists them."""
    blobs = models / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    layers = []
    for i, n in enumerate(sizes):
        data = hashlib.sha256(seed + bytes([i])).digest() * (n // 32 + 1)
        data = data[:n]
        digest = "sha256:" + hashlib.sha256(data).hexdigest()
        (blobs / digest.replace(":", "-")).write_bytes(data)
        layers.append({"mediaType": "application/vnd.ollama.image.model", "digest": digest, "size": n})
    name, tag = model.split(":")
    mdir = models / "manifests" / "registry.ollama.ai" / "library" / name
    mdir.mkdir(parents=True, exist_ok=True)
    manifest = {"schemaVersion": 2, "config": layers[0], "layers": layers[1:]}
    (mdir / tag).write_text(json.dumps(manifest))
    return manifest


def run_job(drive, tmp_path, cmd, model="qwen3:8b", models=None, chunk=256 * 1024):
    token = tmp_path / "drive_token.json"
    token.write_text(json.dumps({"token": "t", "quota_project": "gc-labs-abc123"}))
    src = colab_cache.job(cmd, model, str(token), api=f"{drive.url}/drive/v3", upload=f"{drive.url}/upload/drive/v3",
                          models_dir=str(models or tmp_path / "models"), chunk=chunk)
    env = {**os.environ, "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}
    r = subprocess.run([sys.executable, "-c", src], capture_output=True, text=True, timeout=120, env=env)
    lines = [x for x in r.stdout.splitlines() if x.startswith("CACHE ")]
    assert r.returncode == 0, r.stderr
    return lines


def test_save_then_restore_on_a_fresh_machine(drive, tmp_path):
    models = tmp_path / "models"
    manifest = make_model(models)
    lines = run_job(drive, tmp_path, "save")
    assert lines[-1].startswith("CACHE DONE saved") and lines[0] == f"CACHE progress 0 {300_000 + 1_200_000}"
    digests = sorted(x["digest"].replace(":", "-") for x in [manifest["config"], *manifest["layers"]])
    assert drive.names() == sorted([colab_cache.FOLDER, "manifest registry.ollama.ai/library/qwen3/8b", *digests])
    assert set(drive.auth) == {"gc-labs-abc123"}  # Drive bills the user's project

    fresh = tmp_path / "fresh"
    lines = run_job(drive, tmp_path, "restore", models=fresh)
    assert lines[-1].startswith("CACHE DONE restored")
    for d in digests:
        assert (fresh / "blobs" / d).read_bytes() == (models / "blobs" / d).read_bytes()
    assert json.loads((fresh / "manifests/registry.ollama.ai/library/qwen3/8b").read_text()) == manifest
    assert not list((fresh / "blobs").glob("*.partial"))


def test_saving_again_uploads_nothing(drive, tmp_path):
    make_model(tmp_path / "models")
    run_job(drive, tmp_path, "save")
    before = len(drive.requests)
    assert run_job(drive, tmp_path, "save") == ["CACHE DONE already"]
    assert not any(r.startswith(("POST", "PUT")) for r in drive.requests[before:])


def test_models_share_layers_and_an_update_prunes_the_old_one(drive, tmp_path):
    models = tmp_path / "models"
    make_model(models, "qwen3:8b", seed=b"a")
    run_job(drive, tmp_path, "save")
    old_blobs = {n for n in drive.names() if n.startswith("sha256-")}
    make_model(models, "qwen3:8b", seed=b"b")  # a new version of the same tag
    run_job(drive, tmp_path, "save", "qwen3:8b")
    new_blobs = {n for n in drive.names() if n.startswith("sha256-")}
    assert new_blobs.isdisjoint(old_blobs) and len(new_blobs) == 2  # the old version's layers are gone
    assert drive.names().count("manifest registry.ollama.ai/library/qwen3/8b") == 1


def test_an_upload_continues_after_a_failed_chunk(tmp_path):
    drive = FakeDrive(fail_chunks=2)
    try:
        models = tmp_path / "models"
        make_model(models)
        assert run_job(drive, tmp_path, "save")[-1].startswith("CACHE DONE saved")
        data = {f["name"]: f["data"] for f in drive.files.values() if "data" in f}
        for blob in (models / "blobs").iterdir():
            assert data[blob.name] == blob.read_bytes()
    finally:
        drive.close()


def test_not_enough_drive_space(tmp_path):
    drive = FakeDrive(quota_limit=500_000)
    try:
        make_model(tmp_path / "models")
        lines = run_job(drive, tmp_path, "save")
        assert lines[-1].startswith("CACHE SKIP not enough space on Drive: the model needs 0.0 GB")
        assert not any(n.startswith("sha256-") for n in drive.names())
    finally:
        drive.close()


def test_restore_of_a_model_not_in_the_cache(drive, tmp_path):
    assert run_job(drive, tmp_path, "restore")[-1].startswith("CACHE MISS the cache folder")
    make_model(tmp_path / "models", "qwen3:8b")
    run_job(drive, tmp_path, "save")
    assert run_job(drive, tmp_path, "restore", "gemma4:26b")[-1] == "CACHE MISS this model isn't in the cache yet"


def test_a_damaged_layer_is_refused(drive, tmp_path):
    make_model(tmp_path / "models")
    run_job(drive, tmp_path, "save")
    blob = next(f for f in drive.files.values() if f["name"].startswith("sha256-"))
    blob["data"] = b"x" + blob["data"][1:]
    fresh = tmp_path / "fresh"
    lines = run_job(drive, tmp_path, "restore", models=fresh)
    assert lines[-1].startswith("CACHE FAILED RuntimeError") and "checksum" in lines[-1]
    assert not (fresh / "manifests").exists()  # never a model that looks complete


def test_manifest_names():
    ns: dict = {"ARGS": json.dumps({"api": "", "upload": "", "folder": "", "cmd": "none", "model": ""})}
    exec(colab_cache.JOB.split("try:\n    {")[0], ns)
    key = ns["manifest_key"]
    assert key("qwen3:8b") == "registry.ollama.ai/library/qwen3/8b"
    assert key("llama3") == "registry.ollama.ai/library/llama3/latest"
    assert key("someone/model:q4") == "registry.ollama.ai/someone/model/q4"
    assert key("hf.co/org/repo:Q4_K_M") == "hf.co/org/repo/Q4_K_M"
    for bad in ("qwen3:../../../etc/x", "../x:1", "a/./b:1", "a\\b:1", "a:b/c", "x:.hidden"):
        with pytest.raises(ValueError):
            key(bad)


def test_a_doctored_manifest_cant_write_outside_the_models_folder(drive, tmp_path):
    """Layer digests become file names: one that isn't a sha256 is refused before anything is written."""
    make_model(tmp_path / "models")
    run_job(drive, tmp_path, "save")
    mf = next(f for f in drive.files.values() if f["name"].startswith("manifest "))
    m = json.loads(mf["data"])
    m["layers"][0]["digest"] = "sha256:../../../escaped"
    mf["data"] = json.dumps(m).encode()
    fresh = tmp_path / "fresh"
    lines = run_job(drive, tmp_path, "restore", models=fresh)
    assert lines[-1].startswith("CACHE FAILED ValueError")
    assert not list(tmp_path.glob("**/escaped*")) and not (fresh / "manifests").exists()


# ---------------------------------------------------------------- this PC's view of the cache
import time  # noqa: E402

import httpx  # noqa: E402

from colab_bridge.auth.credentials import NarrowToken  # noqa: E402
from colab_bridge.auth.gcloud_wizard import DRIVE_FILE_SCOPE, GcloudWizard  # noqa: E402
from colab_bridge.backends.base import AuthExpired  # noqa: E402
from colab_bridge.drive_cache import DriveCache, model_name  # noqa: E402
from colab_bridge.ui import views  # noqa: E402


class Creds:
    quota_project = "gc-labs-abc123"

    def __init__(self, error=None):
        self.error = error

    async def drive_token(self):
        if self.error:
            raise self.error
        return NarrowToken("dt", time.time(), time.time() + 3600)


def drive_api(files, quota=None, status=200, body=None):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.headers.get("x-goog-user-project")))
        if status != 200:
            return httpx.Response(status, text=body or "")
        if request.url.path.endswith("/about"):
            return httpx.Response(200, json={"storageQuota": quota or {}})
        if request.method == "DELETE":
            return httpx.Response(204)
        q = request.url.params.get("q", "")
        if "mimeType" in q:
            return httpx.Response(200, json={"files": [{"id": "folder"}] if files is not None else []})
        return httpx.Response(200, json={"files": files or []})

    return httpx.MockTransport(handler), seen


def test_model_names_from_manifest_keys():
    assert model_name("registry.ollama.ai/library/qwen3/8b") == "qwen3:8b"
    assert model_name("registry.ollama.ai/someone/model/q4") == "someone/model:q4"
    assert model_name("hf.co/org/repo/Q4_K_M") == "hf.co/org/repo:Q4_K_M"


async def test_cache_status_lists_models_and_space():
    files = [{"name": "manifest registry.ollama.ai/library/qwen3/8b", "size": "500"},
             {"name": "sha256-aa", "size": "5000000000"}, {"name": "sha256-bb", "size": "1000"}]
    transport, seen = drive_api(files, {"limit": "15000000000", "usage": "6000000000"})
    st = await DriveCache(Creds(), transport).status()
    assert st.state == "ok" and st.models == ["qwen3:8b"] and st.used_bytes == 5_000_001_500
    assert st.free_bytes == 9_000_000_000 and {s[2] for s in seen} == {"gc-labs-abc123"}
    html = views.cache_status_html(st)
    assert "1 model cached" in html and "5.0 GB" in html and "9.0 GB free" in html


async def test_cache_status_problems():
    transport, _ = drive_api(None)
    assert (await DriveCache(Creds(), transport).status()).state == "empty"
    st = await DriveCache(Creds(AuthExpired("no Drive scope")), transport).status()
    assert st.state == "no-access"
    transport, _ = drive_api([], status=403, body='{"error": {"status": "PERMISSION_DENIED", "details": '
                                                  '[{"reason": "SERVICE_DISABLED"}]}}')
    st = await DriveCache(Creds(), transport).status()
    assert st.state == "api-off" and "Turn on the Drive API" in st.detail
    assert "⚠" in views.cache_status_html(st)


async def test_emptying_the_cache_deletes_the_folder():
    transport, seen = drive_api([])
    await DriveCache(Creds(), transport).clear()
    assert ("DELETE", "/drive/v3/files/folder", "gc-labs-abc123") in seen


def test_setup_adds_drive_steps_only_when_the_cache_is_on():
    wiz = GcloudWizard(gcloud="gcloud")
    plain = wiz.steps("gc-labs-abc123")
    assert "drive_api" not in [s.key for s in plain]
    assert all(DRIVE_FILE_SCOPE not in a for s in plain for a in s.args)
    steps = {s.key: s for s in wiz.steps("gc-labs-abc123", drive=True)}
    assert steps["drive_api"].args[:3] == ("services", "enable", "drive.googleapis.com")
    assert DRIVE_FILE_SCOPE in steps["adc"].command_line() and "Drive" in steps["adc"].title
    keys = list(steps)
    assert keys.index("enable") < keys.index("drive_api") < keys.index("adc")
