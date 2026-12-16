"""How the desktop reaches a Colab runtime, from the Phase 0 spike (docs/SPIKE_RESULTS.md).

* :func:`connect_colab`: the fastcolab client, built from discovery documents fetched without
  credentials. Google refuses those documents to ADC credentials with a quota project (403
  ACCESS_DENIED), while real API calls with the same credentials work.
* :func:`retrying`: Colab's Jupyter services drop connections now and then (spike runs 2 and 3);
  calls that are safe to repeat go through this.
* :class:`SshTunnel`: SSH over ``wss://<runtime>/colab/ssh`` with a local port forwarded to
  Ollama on the VM. It streams token by token (run 4), survives proxy-token refreshes (S6) and
  reopens on the same local port if it drops, so the URL handed to apps never changes.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

log = logging.getLogger(__name__)
T = TypeVar("T")

TRANSIENT_NAMES = ("ReadTimeout", "ConnectTimeout", "WriteTimeout", "PoolTimeout", "RemoteProtocolError",
                   "ConnectError", "ReadError", "WriteError", "ConnectionClosed", "connection lost",
                   "ConnectionResetError", "ConnectionAbortedError")


def is_transient(exc: BaseException) -> bool:
    """A timeout or dropped connection (or an error its library marks retryable): worth repeating."""
    if getattr(exc, "retryable", False):
        return True
    text = f"{type(exc).__name__} {exc!r}"
    return isinstance(exc, (TimeoutError, ConnectionError)) or any(n in text for n in TRANSIENT_NAMES)


async def retrying(fn: Callable[[], Awaitable[T]], what: str, attempts: int = 4,
                   sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep) -> T:
    """Run ``fn`` again after 2, 4, 8 s if it fails transiently. Only for calls that are safe to repeat."""
    for i in range(attempts):
        try:
            return await fn()
        except Exception as exc:
            if i == attempts - 1 or not is_transient(exc):
                raise
            log.info("%s: %s; retrying in %d s", what, type(exc).__name__, 2 ** (i + 1))
            await sleep(2 ** (i + 1))
    raise AssertionError("unreachable")


async def fetch_discovery_docs() -> list[dict[str, Any]]:
    import httpx
    from fastcolab.core import COLAB_V1_URL, COLAB_V1BETA_URL

    async def get(url: str) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=30) as c:
            r = await c.get(url)  # deliberately without credentials: see the module docstring
            r.raise_for_status()
            return r.json()

    return [await retrying(lambda u=u: get(u), "discovery document") for u in (COLAB_V1BETA_URL, COLAB_V1_URL)]


async def connect_colab(creds: Any, docs: list[dict[str, Any]] | None = None) -> Any:
    """fastcolab's ``Colab`` without ``Colab.connect``'s refused discovery request."""
    import fastcolab.extras  # noqa: F401  (adds Colab.usage)
    from fastcolab import Colab
    from fastgws.core import GWSApi

    docs = docs or await fetch_discovery_docs()
    v1b, v1 = (GWSApi(service=d.get("name"), version=d.get("version"), creds=creds, doc=d) for d in docs)
    return Colab(v1b, v1, creds=creds, drive=None)


class SshTunnel:
    """A local port on 127.0.0.1 forwarded through Colab's SSH-over-WebSocket to the VM.

    ``url_and_token`` returns the runtime's current proxy URL and token (refreshed by the caller),
    so a reopened tunnel always uses a valid token.
    """

    def __init__(self, url_and_token: Callable[[], Awaitable[tuple[str, str]]], remote_port: int = 11434):
        self.url_and_token = url_and_token
        self.remote_port = remote_port
        self.port: int | None = None
        self._conn: Any = None
        self._listener: Any = None
        self._ws: Any = None
        self._pumps: list[asyncio.Task[None]] = []
        self._lock = asyncio.Lock()
        self.reconnects = 0

    @property
    def alive(self) -> bool:
        return self._conn is not None and not self._conn.is_closed()

    async def open(self) -> int:
        """Open (or reopen) the tunnel; returns the local port, the same one each time."""
        async with self._lock:
            if self._conn is not None and self.alive:
                return self.port  # type: ignore[return-value]
            await self._close_parts()
            url, token = await self.url_and_token()
            await retrying(lambda: self._connect(url, token), "SSH tunnel", attempts=3)
            if self.port is not None:
                self.reconnects += 1
            self.port = self._listener.get_port()
            log.info("SSH tunnel to the runtime on 127.0.0.1:%s", self.port)
            return self.port

    async def ensure(self) -> int:
        """Reopen the tunnel if it dropped (called from the heartbeat)."""
        if self.alive and self.port is not None:
            return self.port
        log.warning("SSH tunnel dropped; reopening on port %s", self.port)
        return await self.open()

    async def _connect(self, url: str, token: str) -> None:
        import asyncssh
        from fastcolab.core import PROXY_HEADER
        from jupyasyncclient.ssh import COLAB_PUBKEY_HEADER, colab_ws_url
        from websockets.asyncio.client import connect

        await self._close_parts()
        key = asyncssh.generate_private_key("ssh-ed25519")  # a throwaway key per connection
        pub = key.export_public_key("openssh").decode().strip()
        self._ws = await connect(colab_ws_url(url, token, mode="proxy"),
                                 additional_headers={PROXY_HEADER: token, COLAB_PUBKEY_HEADER: pub},
                                 compression=None, max_size=None, ping_interval=20, open_timeout=30)
        a, b = socket.socketpair()
        a.setblocking(False)
        b.setblocking(False)
        reader, writer = await asyncio.open_connection(sock=b)
        ws = self._ws

        async def ws_to_sock() -> None:
            try:
                async for frame in ws:
                    writer.write(frame if isinstance(frame, bytes) else frame.encode())
                    await writer.drain()
            except Exception as exc:  # the drop is noticed through the SSH connection closing
                log.debug("tunnel ws->sock ended: %s", exc)
            finally:
                writer.close()

        async def sock_to_ws() -> None:
            try:
                while data := await reader.read(65536):
                    await ws.send(data)
            except Exception as exc:
                log.debug("tunnel sock->ws ended: %s", exc)
            finally:
                with contextlib.suppress(Exception):
                    await ws.close()

        self._pumps = [asyncio.create_task(ws_to_sock(), name="tunnel-in"),
                       asyncio.create_task(sock_to_ws(), name="tunnel-out")]
        # Host-key checking is off: the WebSocket is TLS to Google, authenticated by the proxy token.
        self._conn = await asyncio.wait_for(asyncssh.connect(
            "colab", sock=a, username="root", client_keys=[key], known_hosts=None, agent_path=None,
            config=None, keepalive_interval=30, keepalive_count_max=3), 60)
        # Same local port as before when reopening, so apps keep working.
        self._listener = await self._conn.forward_local_port("127.0.0.1", self.port or 0, "127.0.0.1",
                                                             self.remote_port)

    async def _close_parts(self) -> None:
        if self._listener is not None:
            self._listener.close()
            self._listener = None
        if self._conn is not None:
            self._conn.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._conn.wait_closed(), 5)
            self._conn = None
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.close()
            self._ws = None
        for t in self._pumps:
            t.cancel()
        self._pumps = []

    async def close(self) -> None:
        async with self._lock:
            await self._close_parts()
