"""User-port hardening: body cap, abuse guard and cached-only reads."""

from __future__ import annotations

import gc
import io
import json
import os

import pytest

from backend import app as app_mod
from backend.app import build_app
from backend.metadata import METADATA_VERSION
from backend.services import read_only
from backend.services.read_only import ReadOnlyMiddleware
from backend.trackspace_state import TrackspaceState


class _FakeResponseIterable:
    """WSGI response iterable recording whether/where it was closed."""

    def __init__(self, chunks: list[bytes]):
        self._chunks = iter(chunks)
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._chunks)

    def close(self) -> None:
        self.closed = True


def _call_wsgi(wsgi_app, path, *, remote="1.2.3.4", headers=None):
    captured: dict = {}

    def start_response(status, response_headers, exc_info=None):
        captured["status"] = status
        captured["headers"] = dict(response_headers)

    environ = {
        "REQUEST_METHOD": "GET",
        "PATH_INFO": path,
        "SCRIPT_NAME": "",
        "QUERY_STRING": "",
        "SERVER_NAME": "test",
        "SERVER_PORT": "80",
        "SERVER_PROTOCOL": "HTTP/1.1",
        "wsgi.version": (1, 1),
        "wsgi.url_scheme": "http",
        "wsgi.input": io.BytesIO(b""),
        "wsgi.errors": io.StringIO(),
        "wsgi.multithread": False,
        "wsgi.multiprocess": False,
        "wsgi.run_once": False,
        "REMOTE_ADDR": remote,
    }
    for key, value in (headers or {}).items():
        environ["HTTP_" + key.upper().replace("-", "_")] = value
    iterable = wsgi_app(environ, start_response)
    return iterable, captured


def _read_body(iterable) -> bytes:
    try:
        return b"".join(iterable)
    finally:
        close = getattr(iterable, "close", None)
        if callable(close):
            close()


def _ok_app(environ, start_response):
    body = b"ok"
    start_response(
        "200 OK", [("Content-Type", "text/plain"), ("Content-Length", "2")]
    )
    return [body]


def test_oversized_body_returns_413_json(tmp_path):
    state = TrackspaceState.create(data_dir=str(tmp_path / "data"))
    try:
        app = build_app(state)
        app.config["MAX_CONTENT_LENGTH"] = 64
        client = app.test_client()
        res = client.post("/api/tracks/centroid", json={"paths": ["x" * 200]})
        assert res.status_code == 413
        payload = res.get_json()
        assert payload["ok"] is False
        assert isinstance(payload["error"], str)
    finally:
        state.thread_pool.shutdown(wait=False)


def test_user_port_rate_limit_returns_429_json(monkeypatch):
    monkeypatch.setattr(read_only, "RATE_LIMIT_MAX", 2)
    monkeypatch.setattr(read_only, "RATE_LIMIT_WINDOW", 60.0)
    mw = ReadOnlyMiddleware(_ok_app)

    for _ in range(2):
        iterable, captured = _call_wsgi(
            mw, "/api/settings/read-only", headers={"CF-Connecting-IP": "1.1.1.1"}
        )
        assert captured["status"].startswith("200")
        _read_body(iterable)

    iterable, captured = _call_wsgi(
        mw, "/api/settings/read-only", headers={"CF-Connecting-IP": "1.1.1.1"}
    )
    assert captured["status"].startswith("429")
    assert captured["headers"]["Retry-After"] == "60"
    assert captured["headers"]["Content-Type"].startswith("application/json")
    assert json.loads(_read_body(iterable)) == {
        "ok": False,
        "error": "Too many requests",
    }

    # A different client (CF-Connecting-IP takes precedence over remote_addr)
    # has its own bucket.
    iterable, captured = _call_wsgi(
        mw,
        "/api/settings/read-only",
        remote="1.2.3.4",
        headers={"CF-Connecting-IP": "2.2.2.2"},
    )
    assert captured["status"].startswith("200")
    _read_body(iterable)


def test_upload_chunks_use_separate_rate_bucket(monkeypatch):
    monkeypatch.setattr(read_only, "RATE_LIMIT_MAX", 1)
    monkeypatch.setattr(read_only, "UPLOAD_RATE_LIMIT_MAX", 5)
    mw = ReadOnlyMiddleware(_ok_app)
    headers = {"CF-Connecting-IP": "1.1.1.1"}

    iterable, captured = _call_wsgi(mw, "/api/settings/read-only", headers=headers)
    assert captured["status"].startswith("200")
    _read_body(iterable)
    # Ordinary traffic is now throttled ...
    iterable, captured = _call_wsgi(mw, "/api/settings/read-only", headers=headers)
    assert captured["status"].startswith("429")
    _read_body(iterable)

    # ... while upload requests still have their own, larger budget.
    for i in range(5):
        iterable, captured = _call_wsgi(mw, "/api/library/upload/u1/file", headers=headers)
        assert captured["status"].startswith("200"), i
        _read_body(iterable)
    iterable, captured = _call_wsgi(mw, "/api/library/upload/u1/file", headers=headers)
    assert captured["status"].startswith("429")
    _read_body(iterable)


def test_page_load_burst_is_not_throttled():
    """A normal page load fires these together; none may hit the caps."""
    mw = ReadOnlyMiddleware(_ok_app)
    load_paths = [
        "/api/library/stream",
        "/api/embeddings/status",
        "/api/embeddings/status",
        "/api/analysis/problems",
        "/api/clusters",
        "/api/tracks/similar/warm",
        "/api/embeddings/projection",
        "/api/tracks",
        "/api/jobs/stream",
    ]
    for _ in range(2):  # two users / reloads at once
        for path in load_paths:
            iterable, captured = _call_wsgi(
                mw, path, headers={"CF-Connecting-IP": "1.1.1.1"}
            )
            assert captured["status"].startswith("200"), path
            _read_body(iterable)


def test_long_lived_streams_use_sse_cap_not_heavy_cap(monkeypatch):
    monkeypatch.setattr(read_only, "HEAVY_CONCURRENCY_LIMIT", 1)
    monkeypatch.setattr(read_only, "SSE_CONCURRENCY_LIMIT", 2)
    mw = ReadOnlyMiddleware(_ok_app)
    stream, cap = _call_wsgi(mw, "/api/library/stream", headers={"CF-Connecting-IP": "1.1.1.1"})
    assert cap["status"].startswith("200")
    # The heavy slot is still free.
    heavy, cap_heavy = _call_wsgi(mw, "/api/tracks", headers={"CF-Connecting-IP": "1.1.1.1"})
    assert cap_heavy["status"].startswith("200")
    _read_body(heavy)
    _read_body(stream)


def test_concurrency_limiter_holds_slot_until_close(monkeypatch):
    monkeypatch.setattr(read_only, "HEAVY_CONCURRENCY_LIMIT", 1)
    opened: list[_FakeResponseIterable] = []

    def holding_app(environ, start_response):
        start_response("200 OK", [("Content-Type", "text/plain")])
        it = _FakeResponseIterable([b"a", b"b"])
        opened.append(it)
        return it

    mw = ReadOnlyMiddleware(holding_app)
    first, cap1 = _call_wsgi(mw, "/api/tracks", remote="9.9.9.9")
    assert cap1["status"].startswith("200")

    blocked, cap2 = _call_wsgi(mw, "/api/tracks", remote="9.9.9.9")
    assert cap2["status"].startswith("429")
    assert cap2["headers"]["Content-Type"].startswith("application/json")
    assert json.loads(_read_body(blocked))["ok"] is False

    # Unclassified paths are not subject to the heavy cap.
    light, cap_light = _call_wsgi(mw, "/api/settings/read-only", remote="9.9.9.9")
    assert cap_light["status"].startswith("200")
    _read_body(light)

    # Closing the first response releases the slot and propagates close().
    first.close()
    assert opened[0].closed is True

    second, cap3 = _call_wsgi(mw, "/api/tracks", remote="9.9.9.9")
    assert cap3["status"].startswith("200")
    _read_body(second)  # exhaustion also releases the slot
    assert opened[1].closed is True

    third, cap4 = _call_wsgi(mw, "/api/tracks", remote="9.9.9.9")
    assert cap4["status"].startswith("200")
    _read_body(third)


def test_concurrency_limiter_releases_on_exception(monkeypatch):
    monkeypatch.setattr(read_only, "HEAVY_CONCURRENCY_LIMIT", 1)

    def raising_app(environ, start_response):
        raise RuntimeError("boom")

    mw = ReadOnlyMiddleware(raising_app)
    with pytest.raises(RuntimeError):
        _call_wsgi(mw, "/api/tracks", remote="8.8.8.8")
    # Slot was released: the next call reaches the app (raises) instead of 429.
    with pytest.raises(RuntimeError):
        _call_wsgi(mw, "/api/tracks", remote="8.8.8.8")


def test_concurrency_limiter_releases_when_iterable_is_abandoned(monkeypatch):
    monkeypatch.setattr(read_only, "HEAVY_CONCURRENCY_LIMIT", 1)

    def holding_app(environ, start_response):
        start_response("200 OK", [("Content-Type", "text/plain")])
        return _FakeResponseIterable([b"a"])

    mw = ReadOnlyMiddleware(holding_app)
    first, cap1 = _call_wsgi(mw, "/api/tracks", remote="7.7.7.7")
    assert cap1["status"].startswith("200")
    # Simulate Werkzeug dropping the response iterable without calling close().
    del first
    gc.collect()
    second, cap2 = _call_wsgi(mw, "/api/tracks", remote="7.7.7.7")
    assert cap2["status"].startswith("200")
    _read_body(second)


def test_sse_concurrency_limit_uses_its_own_cap(monkeypatch):
    monkeypatch.setattr(read_only, "SSE_CONCURRENCY_LIMIT", 1)
    monkeypatch.setattr(read_only, "HEAVY_CONCURRENCY_LIMIT", 4)
    opened: list[_FakeResponseIterable] = []

    def stream_app(environ, start_response):
        start_response("200 OK", [("Content-Type", "text/event-stream")])
        it = _FakeResponseIterable([b"data: hi\n\n"])
        opened.append(it)
        return it

    mw = ReadOnlyMiddleware(stream_app)
    first, cap1 = _call_wsgi(mw, "/api/jobs/stream")
    assert cap1["status"].startswith("200")
    _blocked, cap2 = _call_wsgi(mw, "/api/jobs/stream")
    assert cap2["status"].startswith("429")
    first.close()
    assert opened[0].closed is True
    second, cap3 = _call_wsgi(mw, "/api/jobs/stream")
    assert cap3["status"].startswith("200")
    _read_body(second)


def test_centroid_rejects_too_many_and_too_long_paths(tmp_path):
    state = TrackspaceState.create(data_dir=str(tmp_path / "data"))
    try:
        app = build_app(state)
        client = app.test_client()
        res = client.post(
            "/api/tracks/centroid",
            json={"paths": [f"lib/{i}.mp3" for i in range(2001)]},
        )
        assert res.status_code == 400
        assert "too many" in res.get_json()["error"]

        res = client.post(
            "/api/tracks/centroid", json={"paths": ["a" * 1025]}
        )
        assert res.status_code == 400
        assert "too long" in res.get_json()["error"]
    finally:
        state.thread_pool.shutdown(wait=False)


def test_user_port_reads_are_cached_only_without_fingerprint_writes(
    tmp_path, monkeypatch
):
    state = TrackspaceState.create(data_dir=str(tmp_path / "data"))
    try:
        app = build_app(state)
        admin = app.test_client()
        lib = tmp_path / "lib"
        lib.mkdir()
        track = lib / "a.mp3"
        track.write_bytes(b"not real audio")
        res = admin.post("/api/roots/add", json={"path": str(lib)})
        assert res.status_code == 200

        calls: list[tuple[str, str]] = []

        def fake_read_all(path):
            calls.append(("read", path))
            return {
                "artist": "Artist",
                "title": "Title",
                "metadata_version": METADATA_VERSION,
            }

        def fake_fingerprint(path):
            calls.append(("fp", path))
            return "fp1"

        monkeypatch.setattr(app_mod, "read_all", fake_read_all)
        monkeypatch.setattr(app_mod, "compute_fingerprint", fake_fingerprint)
        mtime = os.path.getmtime(track)

        original = app.wsgi_app
        app.wsgi_app = ReadOnlyMiddleware(original)
        try:
            res = admin.get("/api/tracks")
            assert res.status_code == 200
            assert calls == []
            assert state.track_cache.get(str(track), mtime) is None
        finally:
            app.wsgi_app = original

        # Admin port still computes metadata/fingerprint and writes the cache.
        res = admin.get("/api/tracks")
        assert res.status_code == 200
        assert ("read", str(track)) in calls
        assert ("fp", str(track)) in calls
        cached = state.track_cache.get(str(track), mtime)
        assert cached is not None
        assert cached.get("fingerprint") == "fp1"
    finally:
        state.thread_pool.shutdown(wait=False)
