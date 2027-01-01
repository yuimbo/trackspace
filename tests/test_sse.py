"""SSE disconnect detection and middleware slot release."""

from __future__ import annotations

import queue
import socket

import pytest

from backend.services.read_only import ReadOnlyMiddleware
from backend.sse import (
    SSEClientDisconnected,
    client_disconnected,
    next_sse_event,
)


def test_client_disconnected_handles_open_eof_and_missing_socket():
    assert client_disconnected(None) is False
    assert client_disconnected({}) is False

    server, client = socket.socketpair()
    try:
        assert client_disconnected({"werkzeug.socket": server}) is False
        client.close()
        assert client_disconnected({"werkzeug.socket": server}) is True
    finally:
        server.close()


def test_next_sse_event_returns_events_keepalives_and_raises_on_disconnect():
    q: queue.Queue[dict] = queue.Queue()

    # No socket (Flask test client): queue events and keepalive timeouts work.
    q.put({"type": "progress"})
    assert next_sse_event(q, {}, keepalive_after=5, poll_interval=0.01) == {
        "type": "progress"
    }
    assert next_sse_event(q, {}, keepalive_after=0.01, poll_interval=0.005) is None

    # A closed client socket aborts the wait promptly instead of waiting for
    # the keepalive deadline or the next event.
    server, client = socket.socketpair()
    try:
        client.close()
        with pytest.raises(SSEClientDisconnected):
            next_sse_event(
                q,
                {"werkzeug.socket": server},
                keepalive_after=60,
                poll_interval=1.0,
            )
    finally:
        server.close()


def test_middleware_releases_sse_slot_when_client_disconnects():
    server, client = socket.socketpair()
    q: queue.Queue[dict] = queue.Queue()

    def streaming_app(environ, start_response):
        start_response("200 OK", [("Content-Type", "text/event-stream")])

        def generate():
            try:
                while True:
                    event = next_sse_event(
                        q,
                        environ,
                        keepalive_after=60,
                        poll_interval=0.05,
                    )
                    yield b": keepalive\n\n" if event is None else b"data: x\n\n"
            except SSEClientDisconnected:
                return

        return generate()

    middleware = ReadOnlyMiddleware(streaming_app)
    environ = {
        "PATH_INFO": "/api/jobs/stream",
        "REMOTE_ADDR": "127.0.0.1",
        "werkzeug.socket": server,
    }
    started: list[str] = []
    body = middleware(environ, lambda status, headers: started.append(status))
    try:
        assert started == ["200 OK"]
        assert middleware._active["sse"] == 1
        client.close()
        with pytest.raises(StopIteration):
            next(body)
        assert middleware._active["sse"] == 0
    finally:
        client.close()
        server.close()
