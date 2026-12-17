"""The model cache on Google Drive, seen from this PC: what's in it, how much room it takes, emptying it.

The copying itself happens on the GPU machine (:mod:`backends.colab_cache`); this only lists and deletes,
with the same token limited to files this app created.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import httpx

from .backends.base import AuthExpired
from .backends.colab_cache import DRIVE_API, FOLDER

log = logging.getLogger(__name__)
FOLDER_MIME = "application/vnd.google-apps.folder"


@dataclass
class CacheStatus:
    state: str  # "ok", "empty", "no-access" (Drive not approved), "api-off" (Drive API not enabled), "error"
    detail: str = ""
    models: list[str] = field(default_factory=list)
    used_bytes: int = 0
    free_bytes: int | None = None  # None: no limit, or unknown


def model_name(key: str) -> str:
    """``registry.ollama.ai/library/qwen3/8b`` -> ``qwen3:8b`` (the name you'd type)."""
    parts = key.split("/")
    *path, tag = parts
    if path[:2] == ["registry.ollama.ai", "library"]:
        path = path[2:]
    elif path[:1] == ["registry.ollama.ai"]:
        path = path[1:]
    return f"{'/'.join(path)}:{tag}"


class DriveCache:
    def __init__(self, creds: Any, transport: httpx.AsyncBaseTransport | None = None):
        self.creds = creds
        self._transport = transport

    async def _client(self) -> httpx.AsyncClient:
        token = await self.creds.drive_token()
        headers = {"Authorization": f"Bearer {token.token}"}
        if quota := getattr(self.creds, "quota_project", None):
            headers["X-Goog-User-Project"] = quota
        return httpx.AsyncClient(base_url=DRIVE_API, headers=headers, timeout=30, transport=self._transport)

    async def _folder(self, c: httpx.AsyncClient) -> str | None:
        r = await c.get("/files", params={"q": f"name = '{FOLDER}' and mimeType = '{FOLDER_MIME}' and trashed = false",
                                          "fields": "files(id)", "pageSize": 10})
        r.raise_for_status()
        files = r.json().get("files", [])
        return files[0]["id"] if files else None

    async def status(self) -> CacheStatus:
        try:
            async with await self._client() as c:
                about = await c.get("/about", params={"fields": "storageQuota"})
                about.raise_for_status()
                quota = about.json().get("storageQuota", {})
                limit, usage = int(quota.get("limit") or 0), int(quota.get("usage") or 0)
                free = max(0, limit - usage) if limit else None
                fid = await self._folder(c)
                if fid is None:
                    return CacheStatus("empty", free_bytes=free)
                models, used, token = [], 0, None
                while True:
                    params = {"q": f"'{fid}' in parents and trashed = false", "pageSize": 1000,
                              "fields": "nextPageToken, files(name,size)"}
                    if token:
                        params["pageToken"] = token
                    r = await c.get("/files", params=params)
                    r.raise_for_status()
                    for f in r.json().get("files", []):
                        used += int(f.get("size") or 0)
                        if f["name"].startswith("manifest "):
                            models.append(model_name(f["name"][len("manifest "):]))
                    token = r.json().get("nextPageToken")
                    if not token:
                        break
                return CacheStatus("ok" if models else "empty", models=sorted(models), used_bytes=used,
                                   free_bytes=free)
        except AuthExpired as exc:
            return CacheStatus("no-access", str(exc))
        except httpx.HTTPStatusError as exc:
            return _http_status(exc)
        except (httpx.HTTPError, OSError, ValueError) as exc:
            return CacheStatus("error", f"Couldn't reach Google Drive: {exc}")

    async def clear(self) -> None:
        """Delete the cache folder and everything in it (frees the space at once: not via the bin)."""
        async with await self._client() as c:
            fid = await self._folder(c)
            if fid is not None:
                r = await c.delete(f"/files/{fid}")
                if r.status_code != 404:
                    r.raise_for_status()


def _http_status(exc: httpx.HTTPStatusError) -> CacheStatus:
    text = exc.response.text
    if exc.response.status_code == 403 and ("SERVICE_DISABLED" in text or "accessNotConfigured" in text
                                            or "has not been used" in text):
        return CacheStatus("api-off", "The Drive API isn't on for your Google Cloud project yet. Run the Setup "
                                      "step 'Turn on the Drive API'.")
    if exc.response.status_code in (401, 403):
        return CacheStatus("no-access", "Google refused Drive access. Run the Setup step 'Allow this app to use "
                                        "Colab and Drive' again.")
    return CacheStatus("error", f"Google Drive answered {exc.response.status_code}")
