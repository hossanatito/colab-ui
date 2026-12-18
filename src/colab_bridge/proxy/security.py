"""Who may use the local endpoint.

Three independent checks, in order:

1. **Host header** must be a loopback name. Stops DNS-rebinding attacks, where a
   web page makes ``evil.example`` resolve to 127.0.0.1 to reach this port.
2. **Origin header**, when present, must be on the allowlist. Stops any website
   you visit from driving your GPU. A browser request from another site that
   carries no Origin (an ``<img>``, a link, a ``<script>``) is told apart by its
   ``Sec-Fetch-Site`` header and refused too. Command-line tools and editor
   extensions send neither.
3. **API key** (on by default): ``Authorization: Bearer <key>`` or ``x-api-key``.
"""

from __future__ import annotations

import hmac
import secrets
from dataclasses import dataclass
from urllib.parse import urlsplit

from ..auth.secrets import SecretStore

API_KEY_NAME = "proxy-api-key"
KEY_PREFIX = "cob_"
LOOPBACK_NAMES = frozenset({"127.0.0.1", "localhost", "::1"})
# Docker Desktop's fixed name for "this PC" (how Open WebUI in a container reaches us). Not a DNS-rebinding
# risk: rebinding needs a domain the attacker controls, and this name never resolves through public DNS.
PROXY_HOST_NAMES = LOOPBACK_NAMES | {"host.docker.internal"}
# Paths answered without a key: plain liveness probes that reveal nothing.
OPEN_PATHS = frozenset({"/"})


def generate_api_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


def get_or_create_api_key(store: SecretStore) -> str:
    key = store.get(API_KEY_NAME)
    if not key:
        key = generate_api_key()
        store.set(API_KEY_NAME, key)
    return key


def rotate_api_key(store: SecretStore) -> str:
    key = generate_api_key()
    store.set(API_KEY_NAME, key)
    return key


def host_name(host_header: str | None) -> str:
    """'localhost:11434' -> 'localhost'; '[::1]:11434' -> '::1'."""
    if not host_header:
        return ""
    try:
        return (urlsplit(f"//{host_header}").hostname or "").lower()
    except ValueError:  # "[::1" and the like: not a host we serve (a 403, not a crash)
        return ""


def normalise_origin(origin: str) -> str:
    parts = urlsplit(origin.strip())
    if not parts.scheme or not parts.netloc:
        return origin.strip().lower()
    return f"{parts.scheme.lower()}://{parts.netloc.lower()}"


@dataclass(frozen=True)
class Denied:
    status: int
    message: str


class AccessPolicy:
    def __init__(self, *, api_key: str | None, require_key: bool, allowed_origins: list[str]):
        self.api_key = api_key
        self.require_key = require_key
        self.allowed_origins = {normalise_origin(o) for o in allowed_origins}

    def origin_allowed(self, origin: str | None) -> bool:
        return origin is None or normalise_origin(origin) in self.allowed_origins

    def check(self, *, method: str, path: str, host: str | None, origin: str | None,
              authorization: str | None, x_api_key: str | None,
              fetch_site: str | None = None) -> Denied | None:
        if host_name(host) not in PROXY_HOST_NAMES:
            return Denied(403, "Requests must be addressed to localhost")
        if not self.origin_allowed(origin):
            return Denied(403, f"Origin {origin!r} is not allowed. Add it under Settings > Allowed origins "
                               "if you trust it.")
        if origin is None and (fetch_site or "").lower() in ("cross-site", "same-site"):
            return Denied(403, "Requests from web pages must come from an allowed origin")
        open_path = path in OPEN_PATHS and method in ("GET", "HEAD")
        if method == "OPTIONS" or open_path or not self.require_key:
            return None
        presented = x_api_key
        if not presented and authorization and authorization.lower().startswith("bearer "):
            presented = authorization[7:].strip()
        if not presented or not self.api_key or not hmac.compare_digest(presented.encode(), self.api_key.encode()):
            return Denied(401, "Missing or wrong API key. Copy it from the dashboard (Local API section) and "
                               "send it as 'Authorization: Bearer <key>'.")
        return None
