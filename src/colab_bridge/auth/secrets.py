"""Small secret store: Windows Credential Manager via ``keyring``, with a protected-file fallback.

Holds the proxy API key now, and the Google refresh token in Phase 2A.
Fallback file (``secrets.dat`` in the data dir) is encrypted with Windows
DPAPI (only this Windows user can decrypt it) or, on other systems, written
with owner-only permissions.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import sys
from pathlib import Path
from typing import Protocol

from .. import APP_NAME
from ..config import data_dir

log = logging.getLogger(__name__)


class SecretBackend(Protocol):
    name: str

    def get(self, key: str) -> str | None: ...
    def set(self, key: str, value: str) -> None: ...
    def delete(self, key: str) -> None: ...


class KeyringBackend:
    name = "keyring"

    def __init__(self, service: str = APP_NAME):
        import keyring

        self._keyring = keyring
        self.service = service

    @staticmethod
    def usable() -> bool:
        try:
            import keyring
            from keyring.backends import fail

            kr = keyring.get_keyring()
            if isinstance(kr, fail.Keyring):
                return False
            # A chainer with no real backends behind it is as good as failing.
            return getattr(kr, "priority", 1) > 0
        except Exception:
            return False

    def get(self, key: str) -> str | None:
        return self._keyring.get_password(self.service, key)

    def set(self, key: str, value: str) -> None:
        self._keyring.set_password(self.service, key, value)

    def delete(self, key: str) -> None:
        try:
            self._keyring.delete_password(self.service, key)
        except self._keyring.errors.PasswordDeleteError:
            pass


class FileBackend:
    """JSON file of secrets; DPAPI-encrypted on Windows, 0600 elsewhere."""

    name = "file"

    def __init__(self, path: Path | None = None):
        self.path = path or (data_dir() / "secrets.dat")

    def _load(self) -> dict[str, str]:
        if not self.path.exists():
            return {}
        raw = self.path.read_bytes()
        try:
            return json.loads(_unprotect(raw).decode("utf-8"))
        except Exception:
            log.error("Could not read %s; ignoring it", self.path)
            return {}

    def _save(self, data: dict[str, str]) -> None:
        blob = _protect(json.dumps(data).encode("utf-8"))
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(blob)
        os.replace(tmp, self.path)

    def get(self, key: str) -> str | None:
        return self._load().get(key)

    def set(self, key: str, value: str) -> None:
        data = self._load()
        data[key] = value
        self._save(data)

    def delete(self, key: str) -> None:
        data = self._load()
        if data.pop(key, None) is not None:
            self._save(data)


if sys.platform == "win32":

    def _protect(data: bytes) -> bytes:
        import win32crypt

        return b"DPAPI1" + win32crypt.CryptProtectData(data, APP_NAME, None, None, None, 0)

    def _unprotect(blob: bytes) -> bytes:
        import win32crypt

        if not blob.startswith(b"DPAPI1"):
            raise ValueError("not a DPAPI blob")
        return win32crypt.CryptUnprotectData(blob[6:], None, None, None, 0)[1]

else:

    def _protect(data: bytes) -> bytes:
        return b"PLAIN1" + base64.b64encode(data)

    def _unprotect(blob: bytes) -> bytes:
        if not blob.startswith(b"PLAIN1"):
            raise ValueError("unknown secrets format")
        return base64.b64decode(blob[6:])


class SecretStore:
    def __init__(self, backend: SecretBackend | None = None):
        if backend is None:
            forced = os.environ.get("COLAB_BRIDGE_SECRETS")
            backend = KeyringBackend() if forced != "file" and KeyringBackend.usable() else FileBackend()
        self.backend = backend
        log.info("Secrets stored with the %s backend", backend.name)

    def get(self, key: str) -> str | None:
        return self.backend.get(key)

    def set(self, key: str, value: str) -> None:
        self.backend.set(key, value)

    def delete(self, key: str) -> None:
        self.backend.delete(key)
