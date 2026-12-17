"""Google credentials for the Colab API, from the sign-in the Setup tab makes with ``gcloud``.

``gcloud auth application-default login`` leaves a refreshable user credential and a quota
project on disk (Application Default Credentials). The Colab API needs both: without a quota
project its calls fail (spike run 1). From the same refresh token we also mint a token limited to
the ``colaboratory`` scope; that narrow token is the only credential ever sent to the GPU machine,
which uses it to delete itself if the desktop goes quiet (the dead-man's switch).

google-auth is synchronous, so refreshes run in a worker thread.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import UTC
from typing import Any

from ..backends.base import AuthExpired

log = logging.getLogger(__name__)

COLAB_SCOPE = "https://www.googleapis.com/auth/colaboratory"
# Only files this app created: the model cache folder on Drive, nothing else in it.
DRIVE_FILE_SCOPE = "https://www.googleapis.com/auth/drive.file"
EMAIL_SCOPE = "https://www.googleapis.com/auth/userinfo.email"
NARROW_TOKEN_REUSE_S = 30 * 60  # tokens live 60 min; hand out a fresh one well before that


@dataclass
class NarrowToken:
    token: str
    minted_at: float
    expires_at: float  # epoch seconds


class ColabCredentials:
    """Loads, refreshes and narrows the ADC user credential. Raises :class:`AuthExpired` on trouble."""

    def __init__(self, loader: Any = None):
        self._loader = loader or _load_adc
        self._creds: Any = None
        self.quota_project: str | None = None
        self._narrow: NarrowToken | None = None
        self._drive: NarrowToken | None = None
        self._lock = asyncio.Lock()

    async def get(self) -> Any:
        """Valid credentials (refreshed when needed), carrying the quota project."""
        async with self._lock:
            if self._creds is None:
                creds, quota = await asyncio.to_thread(self._loader)
                if not quota:  # checked before caching, so it's checked again on every call until fixed
                    raise AuthExpired("No quota project is set for the Google sign-in. Finish the Setup tab's "
                                      "'Bill API calls to the project' step.")
                self._creds, self.quota_project = creds, quota
            if not self._creds.valid:
                await asyncio.to_thread(_refresh, self._creds)
            return self._creds

    async def narrow_token(self) -> NarrowToken:
        """An access token limited to the colaboratory scope, reused for up to 30 minutes."""
        creds = await self.get()
        n = self._narrow
        if n is not None and time.time() - n.minted_at < NARROW_TOKEN_REUSE_S:
            return n
        token, expires_at = await asyncio.to_thread(_mint_narrow, creds)
        self._narrow = NarrowToken(token, time.time(), expires_at)
        return self._narrow

    async def drive_token(self) -> NarrowToken:
        """A token for Drive files this app created (the model cache), reused for up to 30 minutes.

        Raises :class:`AuthExpired` if the sign-in wasn't approved for Drive (the Setup step adds it)."""
        creds = await self.get()
        d = self._drive
        if d is not None and time.time() - d.minted_at < NARROW_TOKEN_REUSE_S:
            return d
        token, expires_at = await asyncio.to_thread(_mint_narrow, creds, DRIVE_FILE_SCOPE)
        self._drive = NarrowToken(token, time.time(), expires_at)
        return self._drive

    def forget(self) -> None:
        """Drop cached credentials (after signing out or in again)."""
        self._creds, self.quota_project, self._narrow, self._drive = None, None, None, None


def _load_adc() -> tuple[Any, str | None]:
    import google.auth
    from google.auth.exceptions import DefaultCredentialsError

    try:
        creds, project = google.auth.default(scopes=[COLAB_SCOPE, EMAIL_SCOPE])
    except DefaultCredentialsError as exc:
        raise AuthExpired("Not signed in to Google. Open the Setup tab to connect your account.") from exc
    _refresh(creds)
    return creds, getattr(creds, "quota_project_id", None) or project


def _refresh(creds: Any) -> None:
    from google.auth.exceptions import RefreshError, TransportError
    from google.auth.transport.requests import Request

    try:
        creds.refresh(Request())
    except RefreshError as exc:
        raise AuthExpired("Google sign-in expired or was revoked. Open the Setup tab to sign in again.") from exc
    except TransportError as exc:  # offline: not a sign-in problem
        raise ConnectionError(f"Can't reach Google to refresh the sign-in: {exc}") from exc


def _mint_narrow(creds: Any, scope: str = COLAB_SCOPE) -> tuple[str, float]:
    """Exchange the refresh token for an access token with only ``scope``."""
    from google.auth.exceptions import RefreshError
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    refresh_token = getattr(creds, "refresh_token", None)
    if not refresh_token:
        raise AuthExpired("This Google credential can't be narrowed (no refresh token). Sign in again from the "
                          "Setup tab.")
    narrow = Credentials(token=None, refresh_token=refresh_token, client_id=creds.client_id,
                         client_secret=creds.client_secret, token_uri=creds.token_uri, scopes=[scope])
    try:
        narrow.refresh(Request())
    except RefreshError as exc:
        if scope != COLAB_SCOPE and "scope" in str(exc).lower():
            raise AuthExpired("The Google sign-in doesn't include Drive access yet. Run the Setup step "
                              "'Allow this app to use Colab and Drive' again.") from exc
        raise AuthExpired("Google sign-in expired or was revoked. Open the Setup tab to sign in again.") from exc
    expiry = getattr(narrow, "expiry", None)  # naive UTC datetime
    expires_at = expiry.replace(tzinfo=UTC).timestamp() if expiry else time.time() + 3600
    return narrow.token, expires_at
