"""The model cache on Google Drive: a job the GPU machine runs to restore or save one Ollama model.

A fresh Colab machine downloads every model again from the Ollama registry, tens of GB each time. With
the cache on, the machine copies a model's files from a folder on the user's Drive instead, and after a
model is downloaded it copies it there in the background for next time.

Ollama keeps a model as a manifest (``manifests/<host>/<namespace>/<name>/<tag>``, JSON listing the
layers) and one file per layer (``blobs/sha256-<hex>``). The Drive folder holds the same: each layer
once, named by its digest (shared between models), and each manifest as ``manifest <host>/.../<tag>``.
A save uploads the manifest last, so a half-finished save never looks complete; a restore checks every
layer's sha256 before the model is used.

The job runs on the VM as its own detached job (see :mod:`colab_agent`), with the standard library only.
Its Drive token comes from ``drive_token.json``, which the desktop rewrites while the machine runs: the
token is limited to files this app created (``drive.file``) and expires within an hour; the job reads the
file again before each request, so a long transfer outlives any one token. It prints ``CACHE`` lines to
its log, which the desktop follows: ``progress <done> <total>``, then one of ``DONE restored``,
``DONE saved``, ``DONE already``, ``MISS <why>``, ``SKIP <why>`` or ``FAILED <why>``.
"""

from __future__ import annotations

import json

FOLDER = "GC-Labs model cache"
DRIVE_API = "https://www.googleapis.com/drive/v3"
DRIVE_UPLOAD = "https://www.googleapis.com/upload/drive/v3"

JOB = r'''
import hashlib, json, os, re, sys, time, urllib.error, urllib.parse, urllib.request

A = json.loads(ARGS)
API, UPLOAD, FOLDER = A["api"], A["upload"], A["folder"]
MODELS = A.get("models_dir") or os.environ.get("OLLAMA_MODELS") or os.path.expanduser("~/.ollama/models")
CHUNK = A.get("chunk") or 64 << 20  # upload chunk: a multiple of 256 KiB
FOLDER_MIME = "application/vnd.google-apps.folder"
last_said = [0.0]
# Paths are built from these, so nothing else gets through (no "..", no separators).
NAME_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


def say(msg):
    print("CACHE " + msg, flush=True)


def progress(done, total, force=False):
    now = time.time()
    if force or now - last_said[0] >= 3:
        last_said[0] = now
        say(f"progress {done} {total}")


class HttpError(Exception):
    def __init__(self, code, text):
        super().__init__(f"HTTP {code}: {text}")
        self.code = code


def headers(extra=None):
    with open(A["token_file"]) as f:
        t = json.load(f)
    h = {"Authorization": "Bearer " + t["token"]}
    if t.get("quota_project"):
        h["X-Goog-User-Project"] = t["quota_project"]
    h.update(extra or {})
    return h


def call(method, url, body=None, extra=None, raw=False, timeout=120, attempts=5):
    """One Drive request, retried on rate limits, server errors, dropped connections and an expired token."""
    for i in range(attempts):
        h = headers(extra)
        data = body
        if isinstance(body, (dict, list)):
            data = json.dumps(body).encode()
            h["Content-Type"] = "application/json; charset=UTF-8"
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, data=data, method=method, headers=h),
                                       timeout=timeout)
            return r if raw else json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            if e.code == 308 and raw:  # a resumable upload that isn't finished yet
                return e
            text = e.read().decode("utf-8", "replace")[:300]
            if i < attempts - 1 and (e.code in (401, 429, 500, 502, 503, 504)
                                     or (e.code == 403 and "rateLimit" in text)):
                time.sleep(5 if e.code == 401 else 2 ** i * 2)  # 401: the desktop is writing a new token
                continue
            raise HttpError(e.code, text)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            if i < attempts - 1:
                time.sleep(2 ** i * 2)
                continue
            raise


def q(s):
    return s.replace("\\", "\\\\").replace("'", "\\'")


def folder_id(create):
    query = f"name = '{q(FOLDER)}' and mimeType = '{FOLDER_MIME}' and trashed = false"
    r = call("GET", API + "/files?" + urllib.parse.urlencode({"q": query, "fields": "files(id)", "pageSize": 10}))
    if r.get("files"):
        return r["files"][0]["id"]
    if not create:
        return None
    return call("POST", API + "/files?fields=id", {"name": FOLDER, "mimeType": FOLDER_MIME})["id"]


def listing(fid):
    out, token = {}, None
    while True:
        params = {"q": f"'{fid}' in parents and trashed = false", "fields": "nextPageToken, files(id,name,size)",
                  "pageSize": 1000}
        if token:
            params["pageToken"] = token
        r = call("GET", API + "/files?" + urllib.parse.urlencode(params))
        for f in r.get("files", []):
            out.setdefault(f["name"], f)
        token = r.get("nextPageToken")
        if not token:
            return out


def manifest_key(model):
    """Where Ollama keeps a model's manifest, relative to manifests/ (as Drive's file name uses it)."""
    name, _, tag = model.strip().partition(":")
    parts = [p for p in name.split("/") if p]
    if len(parts) == 1:
        parts = ["registry.ollama.ai", "library", *parts]
    elif len(parts) == 2:
        parts = ["registry.ollama.ai", *parts]
    parts.append(tag or "latest")
    if not all(NAME_PART.fullmatch(p) for p in parts):
        raise ValueError(f"{model!r} isn't a model name")
    return "/".join(parts)


def manifest_file(model):
    key = manifest_key(model)
    path = os.path.join(MODELS, "manifests", *key.split("/"))
    if not os.path.exists(path):  # Ollama matches names without regard to case
        lowered = os.path.join(MODELS, "manifests", *key.lower().split("/"))
        if os.path.exists(lowered):
            return key.lower(), lowered
    return key, path


def layers(manifest):
    out = [x for x in [manifest.get("config"), *manifest.get("layers", [])] if x and x.get("digest")]
    for x in out:  # a manifest read from Drive is checked before its digests become file names
        size = x.get("size")
        if not DIGEST.fullmatch(str(x["digest"])) or not isinstance(size, int) or size < 0:
            raise ValueError("the manifest lists a layer that isn't a sha256 digest and size")
    return out


def blob_name(digest):
    return digest.replace(":", "-")


def gb(n):
    return f"{n / 1e9:.1f} GB"


def download(file_id, dest, digest, size, done, total):
    """Copy one layer from Drive to blobs/, resuming a partial copy; checked against its sha256."""
    part = dest + ".partial"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > size:
        os.remove(part)
        have = 0
    h = hashlib.sha256()
    if have:
        with open(part, "rb") as f:
            for block in iter(lambda: f.read(8 << 20), b""):
                h.update(block)
    tries = 0
    while have < size:
        try:
            r = call("GET", f"{API}/files/{file_id}?alt=media", extra={"Range": f"bytes={have}-"}, raw=True,
                     timeout=300)
            if r.status == 200 and have:  # the server sent the whole file: start again
                have, h = 0, hashlib.sha256()
                open(part, "wb").close()
            with open(part, "ab") as f:
                for block in iter(lambda: r.read(8 << 20), b""):
                    f.write(block)
                    h.update(block)
                    have += len(block)
                    progress(done + have, total)
        except (HttpError, urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            tries += 1
            if tries > 5:
                raise
            print(f"download of {os.path.basename(dest)} interrupted ({e}); resuming", flush=True)
            time.sleep(5)
    if "sha256:" + h.hexdigest() != digest:
        os.remove(part)
        raise RuntimeError(f"{os.path.basename(dest)} doesn't match its checksum")
    os.replace(part, dest)
    return done + size


def upload(path, name, parent, size, done, total):
    """Copy one file to the Drive folder with a resumable upload, continuing after dropped connections."""
    r = call("POST", UPLOAD + "/files?uploadType=resumable&fields=id", {"name": name, "parents": [parent]},
             extra={"X-Upload-Content-Length": str(size), "X-Upload-Content-Type": "application/octet-stream"},
             raw=True)
    session = r.headers["Location"]
    pos, tries = 0, 0
    with open(path, "rb") as f:
        while True:
            f.seek(pos)
            block = f.read(CHUNK)
            rng = f"bytes {pos}-{pos + len(block) - 1}/{size}" if block else f"bytes */{size}"
            try:
                resp = call("PUT", session, block, extra={"Content-Range": rng}, raw=True, timeout=900, attempts=1)
            except (HttpError, urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                tries += 1
                if tries > 8 or (isinstance(e, HttpError) and e.code == 404):  # 404: the upload session expired
                    raise
                print(f"upload of {name} interrupted ({e}); resuming", flush=True)
                time.sleep(min(60, 2 ** tries))
                resp = call("PUT", session, b"", extra={"Content-Range": f"bytes */{size}"}, raw=True)
            if resp.status in (200, 201):
                progress(done + size, total)
                return done + size
            got = resp.headers.get("Range")  # "bytes=0-N": what Drive has so far
            pos = int(got.rsplit("-", 1)[1]) + 1 if got else 0
            progress(done + pos, total)


def delete(file_id):
    try:
        call("DELETE", f"{API}/files/{file_id}", raw=True)
    except HttpError as e:
        if e.code != 404:
            raise


def restore(model):
    key, mpath = manifest_file(model)
    fid = folder_id(False)
    if fid is None:
        return say("MISS the cache folder doesn't exist yet")
    files = listing(fid)
    mf = files.get("manifest " + key)
    if mf is None:
        return say("MISS this model isn't in the cache yet")
    manifest_bytes = call("GET", f"{API}/files/{mf['id']}?alt=media", raw=True).read()
    manifest = json.loads(manifest_bytes)
    os.makedirs(os.path.join(MODELS, "blobs"), exist_ok=True)
    need = []
    for layer in layers(manifest):
        dest = os.path.join(MODELS, "blobs", blob_name(layer["digest"]))
        if os.path.exists(dest) and os.path.getsize(dest) == layer["size"]:
            continue
        f = files.get(blob_name(layer["digest"]))
        if f is None:
            return say(f"MISS a layer of this model is missing from the cache ({layer['digest'][:19]})")
        need.append((f["id"], dest, layer["digest"], layer["size"]))
    total = sum(n[3] for n in need)
    done = 0
    progress(0, total, force=True)
    for file_id, dest, digest, size in need:
        done = download(file_id, dest, digest, size, done, total)
    os.makedirs(os.path.dirname(mpath), exist_ok=True)
    with open(mpath + ".tmp", "wb") as f:
        f.write(manifest_bytes)
    os.replace(mpath + ".tmp", mpath)
    progress(total, total, force=True)
    say(f"DONE restored {gb(total)}")


def save(model):
    key, mpath = manifest_file(model)
    if not os.path.exists(mpath):
        return say("SKIP the model isn't on this machine")
    with open(mpath, "rb") as f:
        manifest_bytes = f.read()
    manifest = json.loads(manifest_bytes)
    fid = folder_id(True)
    files = listing(fid)
    todo = []
    for layer in layers(manifest):
        f = files.get(blob_name(layer["digest"]))
        if f is None or int(f.get("size") or -1) != layer["size"]:
            todo.append(layer)
    old = files.get("manifest " + key)
    if not todo and old is not None and int(old.get("size") or -1) == len(manifest_bytes):
        return say("DONE already")
    total = sum(x["size"] for x in todo)
    quota = call("GET", API + "/about?fields=storageQuota").get("storageQuota", {})
    limit, usage = int(quota.get("limit") or 0), int(quota.get("usage") or 0)
    if limit and limit - usage < total + (200 << 20):
        return say(f"SKIP not enough space on Drive: the model needs {gb(total)}, {gb(max(0, limit - usage))} is free")
    done = 0
    progress(0, total, force=True)
    for layer in todo:
        path = os.path.join(MODELS, "blobs", blob_name(layer["digest"]))
        done = upload(path, blob_name(layer["digest"]), fid, layer["size"], done, total)
    tmp = os.path.join(os.path.dirname(A["token_file"]), "manifest.upload")
    with open(tmp, "wb") as f:
        f.write(manifest_bytes)
    upload(tmp, "manifest " + key, fid, len(manifest_bytes), total, total)
    if old is not None:
        delete(old["id"])  # the previous version of this model; its layers go in the prune below
    prune(fid)
    say(f"DONE saved {gb(total)}")


def prune(fid):
    """Delete layers no cached model uses any more (left by an older version of a model)."""
    files = listing(fid)
    used = set()
    for name, f in files.items():
        if name.startswith("manifest "):
            try:
                m = json.loads(call("GET", f"{API}/files/{f['id']}?alt=media", raw=True).read())
                used.update(blob_name(x["digest"]) for x in layers(m))
            except Exception:
                return  # can't tell what's in use: keep everything
    for name, f in files.items():
        if name.startswith("sha256-") and name not in used:
            delete(f["id"])


try:
    {"restore": restore, "save": save}[A["cmd"]](A["model"])
except HttpError as e:
    say(f"FAILED Google Drive answered {e}")
except Exception as e:
    say(f"FAILED {type(e).__name__}: {e}"[:400])
'''


def job(cmd: str, model: str, token_file: str, *, api: str = DRIVE_API, upload: str = DRIVE_UPLOAD,
        folder: str = FOLDER, models_dir: str | None = None, chunk: int | None = None) -> str:
    """The job's source with its arguments: ``cmd`` is "restore" or "save"."""
    args = {"cmd": cmd, "model": model, "token_file": token_file, "api": api, "upload": upload, "folder": folder,
            "models_dir": models_dir, "chunk": chunk}
    return f"ARGS = {json.dumps(json.dumps(args))}\n" + JOB
