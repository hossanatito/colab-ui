"""Settings, on-disk paths and defaults.

Everything the app persists lives under one data directory:
``%APPDATA%\\GC-Labs`` on Windows (roaming profile), the platform
equivalent elsewhere. Set ``COLAB_BRIDGE_HOME`` to override it (tests do this).
A folder left by the app's earlier name (``ColabOllamaBridge``) is moved there on first start.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from enum import StrEnum
from pathlib import Path
from typing import Any

from platformdirs import user_data_dir
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, field_validator

from . import APP_DIR, LEGACY_APP_DIR

log = logging.getLogger(__name__)

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class BackendKind(StrEnum):
    COLAB = "colab"  # the real thing
    LOCAL = "local"  # a local Ollama, for development
    FAKE = "fake"  # scripted fake, for tests and UI work


def data_dir() -> Path:
    """Directory holding settings, the history DB, logs and runtime state."""
    override = os.environ.get("COLAB_BRIDGE_HOME")
    path = Path(override) if override else _migrated(Path(user_data_dir(APP_DIR, appauthor=False, roaming=True)))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _migrated(path: Path) -> Path:
    """Move the folder from before the rename to its new name, once; keep using it if it can't move."""
    legacy = path.with_name(LEGACY_APP_DIR)
    if path.exists() or not legacy.is_dir():
        return path
    try:
        legacy.rename(path)
        log.info("Moved the data folder from %s to %s", legacy, path)
        return path
    except OSError as exc:  # e.g. a file in it is open in another program
        log.warning("Couldn't move %s to %s (%s); using the old folder", legacy, path, exc)
        return legacy


def logs_dir() -> Path:
    path = data_dir() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def settings_path() -> Path:
    return data_dir() / "settings.json"


def history_db_path() -> Path:
    return data_dir() / "history.db"


def runtime_state_path() -> Path:
    """Where the active runtime's ID is recorded, so a crash can't orphan it."""
    return data_dir() / "active_runtime.json"


class Settings(BaseModel):
    """User-visible settings. Unknown keys in the file are ignored, missing keys take defaults."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True)
    # Values set for this run only (command-line flags): used, but saved as they were before.
    _run_only: dict[str, Any] = PrivateAttr(default_factory=dict)

    # --- Servers (always loopback; see validator) ---
    ui_host: str = "127.0.0.1"
    ui_port: int = Field(7860, ge=1024, le=65535)
    proxy_host: str = "127.0.0.1"
    proxy_port: int = Field(11434, ge=1024, le=65535)
    proxy_port_fallback: int = Field(11435, ge=1024, le=65535)
    open_browser_on_start: bool = True

    # --- Proxy security ---
    require_api_key: bool = True
    # Extra browser origins allowed to call the proxy (e.g. "http://localhost:3000" for Open WebUI).
    allowed_origins: list[str] = Field(default_factory=list)

    # --- Runtime ---
    backend: BackendKind = BackendKind.COLAB
    accelerator: str = "auto"  # "auto" or an accelerator name from runtimespecs.list ("L4", "G4", ...)
    auto_preference: list[str] = Field(default_factory=lambda: ["L4", "G4", "A100", "H100", "T4"])
    default_model: str = "qwen3.6:27b"
    # T4 and A100 come as a standard or a high-RAM machine (more system memory, a few more units an hour).
    # Off: standard. Only matters for models too big for the GPU, whose overflow runs from system memory.
    high_ram: bool = False
    local_ollama_url: str = "http://127.0.0.1:11434"
    # Keep downloaded models in a folder on Google Drive, so a fresh machine copies them from there instead of
    # downloading them again. Needs the Drive steps in Setup.
    drive_cache: bool = False
    # When every GPU is taken: how long a start keeps asking (0 = until "Stop waiting"). No units are
    # spent while waiting.
    queue_wait_minutes: int = Field(30, ge=0, le=720)
    # Auto skips GPU types that cost more than this many units an hour (None = any).
    auto_max_units_per_hour: float | None = Field(None, gt=0)

    # --- Compute-unit protection ---
    keep_alive_heartbeat: bool = True
    idle_timeout_minutes: int = 30  # 0 = disabled
    deadman_minutes: int = Field(10, ge=3, le=120)
    stop_on_sleep: bool = True
    auto_start_on_request: bool = True
    wake_cooldown_minutes: int = Field(5, ge=0, le=120)
    # How long an API request may wait for a GPU it woke (0 = answer 503 at once while it boots).
    wake_wait_seconds: int = Field(300, ge=0, le=900)
    session_unit_cap: float | None = None  # stop the runtime after this many units in one session
    min_balance_units: float = Field(5.0, ge=0)  # refuse to start below this balance

    # --- History ---
    save_external_chats: bool = True
    save_completion_requests: bool = False  # autocomplete / FIM go to the request log only

    @field_validator("ui_host", "proxy_host")
    @classmethod
    def _loopback_only(cls, v: str) -> str:
        if v not in LOOPBACK_HOSTS:
            raise ValueError(f"{v!r} is not a loopback address; the bridge never listens on the network")
        return v

    @field_validator("idle_timeout_minutes")
    @classmethod
    def _idle_choices(cls, v: int) -> int:
        if v < 0:
            raise ValueError("idle timeout cannot be negative")
        return v

    @field_validator("accelerator")
    @classmethod
    def _accel_norm(cls, v: str) -> str:
        v = v.strip()
        return "auto" if v.lower() == "auto" else v.upper()

    # ------------------------------------------------------------------ IO
    @classmethod
    def load(cls, path: Path | None = None) -> Settings:
        """Load settings; a corrupt file is moved aside and defaults are used."""
        path = path or settings_path()
        if not path.exists():
            return cls()
        try:
            raw: Any = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("settings file is not a JSON object")
            return cls.model_validate(raw)
        except (ValueError, ValidationError) as exc:
            backup = path.with_suffix(".corrupt.json")
            log.warning("Settings file unreadable (%s); moved to %s and using defaults", exc, backup)
            path.replace(backup)
            return cls()

    def set_for_this_run(self, **values: Any) -> None:
        """Override settings without saving them (``--backend fake`` mustn't stick for later launches)."""
        for key, value in values.items():
            self._run_only.setdefault(key, self.model_dump(mode="json")[key])
            setattr(self, key, value)

    def keep(self, *keys: str) -> None:
        """The user changed these on purpose: save them from now on."""
        for key in keys:
            self._run_only.pop(key, None)

    def save(self, path: Path | None = None) -> None:
        """Atomic write (temp file + replace) so a crash never leaves half a file."""
        path = path or settings_path()
        data = {**self.model_dump(mode="json"), **self._run_only}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, path)


IS_WINDOWS = sys.platform == "win32"
