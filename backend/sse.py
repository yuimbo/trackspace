from __future__ import annotations

import queue
import select
import socket
import time
from collections.abc import Iterator
from typing import Any

from flask import Response

#: Idle streams emit a keepalive comment after this many seconds.
KEEPALIVE_INTERVAL = 10.0
#: How often an idle stream checks whether its client socket has closed.
DISCONNECT_POLL_INTERVAL = 0.5


class SSEClientDisconnected(Exception):
    """Raised when the client behind an SSE response has closed its socket."""


def sse_response(events: Iterator[str]) -> Response:
    """Return a Flask SSE response with shared headers."""
    return Response(
        events,
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _client_socket(environ: dict[str, Any] | None) -> Any:
    if not environ:
        return None
    # Werkzeug's dev server sets ``werkzeug.socket``; gunicorn sets its own.
    for key in ("werkzeug.socket", "gunicorn.socket"):
        sock = environ.get(key)
        if sock is not None:
            return sock
    return None


def client_disconnected(environ: dict[str, Any] | None) -> bool:
    """Best-effort non-blocking check for a closed SSE client socket.

    Returns False when no server socket is exposed (test clients, some WSGI
    servers) so streams keep their normal keepalive-based cleanup there.
    """
    sock = _client_socket(environ)
    if sock is None:
        return False
    try:
        readable, _, _ = select.select([sock], [], [], 0)
    except (OSError, ValueError):
        return True
    if not readable:
        return False
    try:
        data = sock.recv(1, socket.MSG_PEEK)
    except BlockingIOError:
        return False
    except ValueError:
        # TLS sockets reject ``MSG_PEEK``; don't misread that as EOF.
        return False
    except OSError:
        return True
    return data == b""


def next_sse_event(
    q: queue.Queue[Any],
    environ: dict[str, Any] | None,
    *,
    keepalive_after: float = KEEPALIVE_INTERVAL,
    poll_interval: float = DISCONNECT_POLL_INTERVAL,
) -> Any | None:
    """Wait for the next queued event, or None when a keepalive is due.

    Polls the client socket between short queue waits so a closed tab frees its
    middleware slot promptly instead of waiting for the next keepalive write.
    Raises :class:`SSEClientDisconnected` once the client socket reaches EOF.
    """
    deadline = time.monotonic() + keepalive_after
    while True:
        if client_disconnected(environ):
            raise SSEClientDisconnected
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        try:
            return q.get(timeout=min(poll_interval, remaining))
        except queue.Empty:
            continue
