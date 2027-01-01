"""The read-only user port must not disclose local filesystem paths."""

from __future__ import annotations

import json
import os

from backend.app import build_app
from backend.jobs import KIND_FEATURES
from backend.services.read_only import ReadOnlyMiddleware
from backend.services.redaction import redact_error, redact_local_paths
from backend.trackspace_state import TrackspaceState


def test_redact_local_paths_replaces_absolute_paths():
    assert redact_local_paths("open '/Users/me/Music/a.mp3' failed") == (
        "open '<path>' failed"
    )
    assert redact_local_paths("FileNotFoundError: /tmp/x/y.wav") == (
        "FileNotFoundError: <path>"
    )
    assert redact_local_paths("decode failed: bad input") == (
        "decode failed: bad input"
    )
    assert redact_local_paths("a/b relative path stays") == "a/b relative path stays"
    assert redact_error(None) is None
    assert redact_error(123) == "123"
    assert redact_local_paths("see https://example.com/path/to/x") == (
        "see https://example.com/path/to/x"
    )


def test_folders_hide_abs_path_on_user_port(tmp_path):
    lib = tmp_path / "lib"
    (lib / "Album").mkdir(parents=True)
    state = TrackspaceState.create(data_dir=str(tmp_path / "data"))
    state.roots = {"r1": str(lib)}
    app = build_app(state)
    client = app.test_client()
    try:
        admin_body = client.get("/api/folders").get_json()
        assert admin_body["roots"][0]["abs_path"] == str(lib)
        admin_html = client.get("/partials/folder-tree").get_data(as_text=True)
        assert f'data-root-abs="{lib}"' in admin_html

        original = app.wsgi_app
        app.wsgi_app = ReadOnlyMiddleware(original)
        try:
            user_body = client.get("/api/folders").get_json()
            root = user_body["roots"][0]
            assert "abs_path" not in root
            assert str(lib) not in json.dumps(user_body)
            user_html = client.get("/partials/folder-tree").get_data(as_text=True)
            assert "data-root-abs" not in user_html
            assert str(lib) not in user_html
        finally:
            app.wsgi_app = original
    finally:
        state.thread_pool.shutdown(wait=False)


def test_imprint_temp_roots_hide_paths_on_user_port(tmp_path):
    ext = tmp_path / "external"
    ext.mkdir()
    state = TrackspaceState.create(data_dir=str(tmp_path / "data"))
    state.roots = {"r1": str(ext)}
    state.temp_roots = {"r1"}
    app = build_app(state)
    client = app.test_client()
    try:
        admin_body = client.get("/api/supervised/imprint/temp_roots").get_json()
        assert admin_body == {
            "ok": True,
            "roots": [{"root_id": "r1", "path": str(ext)}],
        }

        original = app.wsgi_app
        app.wsgi_app = ReadOnlyMiddleware(original)
        try:
            res = client.get("/api/supervised/imprint/temp_roots")
            assert res.get_json() == {"ok": True, "roots": []}
            assert str(ext) not in res.get_data(as_text=True)
        finally:
            app.wsgi_app = original
    finally:
        state.thread_pool.shutdown(wait=False)


def test_failures_and_problems_redact_paths_on_user_port(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir(parents=True)
    track = lib / "a.mp3"
    track.write_bytes(b"ID3\x00fake")
    state = TrackspaceState.create(data_dir=str(tmp_path / "data"))
    state.roots = {"r1": str(lib)}
    state.track_cache.put(
        str(track),
        os.path.getmtime(str(track)),
        {"path": str(track), "fingerprint": "fp1", "title": "A"},
    )
    secret_error = f"decode failed: {track}"
    queue = state.job_queue
    queue.enqueue_many(KIND_FEATURES, [("r1/a.mp3", {"path": "r1/a.mp3"})])
    queue.fail(queue.claim(KIND_FEATURES)[0], secret_error, retry=False)

    app = build_app(state)
    client = app.test_client()
    try:
        admin_failures = client.get("/api/jobs/failures").get_json()["failures"]
        assert admin_failures[0]["error"] == secret_error
        admin_problems = client.get("/api/analysis/problems").get_json()
        assert admin_problems["failed"][0]["errors"] == [secret_error]

        original = app.wsgi_app
        app.wsgi_app = ReadOnlyMiddleware(original)
        try:
            failures_res = client.get("/api/jobs/failures")
            assert failures_res.get_json()["failures"][0]["error"] == (
                "decode failed: <path>"
            )
            assert str(lib) not in failures_res.get_data(as_text=True)

            problems_res = client.get("/api/analysis/problems")
            body = problems_res.get_json()
            assert body["failed"] == [
                {
                    "path": "r1/a.mp3",
                    "kinds": [KIND_FEATURES],
                    "errors": ["decode failed: <path>"],
                }
            ]
            assert str(lib) not in problems_res.get_data(as_text=True)
        finally:
            app.wsgi_app = original
    finally:
        state.thread_pool.shutdown(wait=False)


def test_model_errors_redacted_on_user_port(tmp_path, monkeypatch):
    from backend.embeddings import layout, maest

    state = TrackspaceState.create(data_dir=str(tmp_path / "data"))
    app = build_app(state)
    client = app.test_client()
    monkeypatch.setattr(maest, "load_error", lambda: "missing /Users/me/model.pt")
    monkeypatch.setattr(
        layout, "load_error", lambda: "missing /tmp/clap/model.bin"
    )
    try:
        admin_body = client.get("/api/embeddings/status?models_only=1").get_json()
        assert admin_body["maest_error"] == "missing /Users/me/model.pt"

        original = app.wsgi_app
        app.wsgi_app = ReadOnlyMiddleware(original)
        try:
            body = client.get("/api/embeddings/status?models_only=1").get_json()
            assert body["maest_error"] == "missing <path>"
            jobs_body = client.get("/api/jobs/status").get_json()
            assert jobs_body["models"]["maest_error"] == "missing <path>"
            assert jobs_body["models"]["clap_error"] == "missing <path>"
        finally:
            app.wsgi_app = original
    finally:
        state.thread_pool.shutdown(wait=False)
