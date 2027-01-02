"""Tests for resumable uploads, quota and upload HTTP routes."""

from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from flask import Flask

from backend.factory import _register_error_handlers
from backend.routes.api_uploads import create_api_uploads_blueprint
from backend.services.library_registry import LibraryRegistry
from backend.services.read_only import ReadOnlyMiddleware
from backend.services.uploads import (
    UploadLimitError,
    UploadManager,
    UploadOffsetError,
    UploadQuotaError,
    UploadValidationError,
)
from backend.services.users import UserStore


class Env:
    def __init__(self, tmp_path: Path, *, quota_gb: float = 200.0) -> None:
        self.tmp_path = tmp_path
        self.data_dir = tmp_path / "data"
        self.users_dir = tmp_path / "users"
        self.users = UserStore(str(self.data_dir))
        self.registry = LibraryRegistry(
            {}, {}, self.users, str(self.users_dir)
        )
        self.alice = self.users.create_user("alice", "secret123")
        self.registry.ensure_user_dirs(self.alice["username"])
        self.registry.register_user_libraries()
        self.library_id = self.alice["library_id"]
        self.library_dir = (
            self.users_dir / self.alice["username"] / "library"
        )
        self.staging_root = (
            self.users_dir / self.alice["username"] / "staging"
        )
        self.manager = UploadManager(
            str(self.data_dir), self.registry, self.users, quota_gb=quota_gb
        )


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def _start_env(tmp_path, *, quota_gb):
    return Env(tmp_path, quota_gb=quota_gb)


def test_start_session_rejects_invalid_paths_extensions_and_oversize(env):
    deep = "/".join(["d"] * 17) + "/song.mp3"
    long_part = ("a" * 201) + ".mp3"
    files = [
        {"relpath": "../evil.mp3", "size": 10},
        {"relpath": "/abs.mp3", "size": 10},
        {"relpath": "a\\b.mp3", "size": 10},
        {"relpath": "a//b.mp3", "size": 10},
        {"relpath": "a/./b.mp3", "size": 10},
        {"relpath": "C:/drive.mp3", "size": 10},
        {"relpath": deep, "size": 10},
        {"relpath": long_part, "size": 10},
        {"relpath": "notes.txt", "size": 10},
        {"relpath": "ok.mp3", "size": env.manager.max_file_bytes + 1},
        {"relpath": "neg.mp3", "size": -1},
    ]
    result = env.manager.start_session(env.library_id, env.alice["id"], files)
    assert result["accepted"] == []
    assert len(result["rejected"]) == len(files)
    assert all(item["reason"] for item in result["rejected"])
    assert env.manager.session_status(result["upload_id"])["files"] == []


def test_start_session_rejects_wma_with_clear_reason(env):
    files = [
        {"relpath": "Album/song.wma", "size": 10},
        {"relpath": "Album/ok.mp3", "size": 10},
    ]
    result = env.manager.start_session(env.library_id, env.alice["id"], files)
    assert [a["relpath"] for a in result["accepted"]] == ["Album/ok.mp3"]
    assert result["rejected"] == [
        {
            "relpath": "Album/song.wma",
            "reason": "WMA is not supported for upload (browsers cannot preview it); convert to MP3 first",
        }
    ]


def test_start_session_skips_identical_existing_file(env):
    existing = env.library_dir / "Album" / "song.mp3"
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_bytes(b"x" * 10)

    result = env.manager.start_session(
        env.library_id,
        env.alice["id"],
        [
            {"relpath": "Album/song.mp3", "size": 10},
            {"relpath": "Album/other.mp3", "size": 20},
        ],
    )
    assert [a["relpath"] for a in result["accepted"]] == ["Album/other.mp3"]
    assert [s["relpath"] for s in result["skipped"]] == ["Album/song.mp3"]
    assert result["rejected"] == []


def test_start_session_quota_exceeded(tmp_path):
    # ~10 KB quota; a 20 KB file must be refused before any session exists.
    env = _start_env(tmp_path, quota_gb=10 * 1024 / (1024**3))
    with pytest.raises(UploadQuotaError):
        env.manager.start_session(
            env.library_id,
            env.alice["id"],
            [{"relpath": "big.mp3", "size": 20 * 1024}],
        )


def test_chunked_upload_offsets_resume_commit_and_callback(env):
    content = bytes(range(256)) * 4  # 1024 bytes
    result = env.manager.start_session(
        env.library_id,
        env.alice["id"],
        [{"relpath": "Album/track.mp3", "size": len(content)}],
    )
    upload_id = result["upload_id"]
    relpath = "Album/track.mp3"
    committed: list[tuple[str, str, str]] = []
    env.manager.on_committed = lambda lib, rel, abs_p: committed.append(
        (lib, rel, abs_p)
    )

    first = env.manager.receive_chunk(upload_id, relpath, 0, content[:400])
    assert first["received"] == 400
    assert first["complete"] is False
    assert first["status"] == "uploading"

    with pytest.raises(UploadOffsetError) as exc_info:
        env.manager.receive_chunk(upload_id, relpath, 100, content[400:600])
    assert exc_info.value.received == 400

    status = env.manager.file_status(upload_id, relpath)
    assert status["received"] == 400
    assert status["complete"] is False

    second = env.manager.receive_chunk(upload_id, relpath, 400, content[400:])
    assert second["received"] == len(content)
    assert second["complete"] is True
    assert second["status"] == "committed"
    assert second["sha256"] == hashlib.sha256(content).hexdigest()

    dest = env.library_dir / "Album" / "track.mp3"
    assert dest.read_bytes() == content
    assert direct_part_files(env.staging_root / upload_id) == []
    assert len(committed) == 1
    lib_id, rel, abs_path = committed[0]
    assert lib_id == env.library_id
    assert rel == relpath
    assert Path(abs_path) == dest

    assert env.manager.session_status(upload_id)["files"][0]["status"] == "committed"
    finished = env.manager.finish_session(upload_id)
    assert finished["status"] == "closed"


def direct_part_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return list(root.rglob("*.part"))


def test_slow_chunk_body_does_not_block_other_files(env):
    result = env.manager.start_session(
        env.library_id,
        env.alice["id"],
        [
            {"relpath": "a.mp3", "size": 4},
            {"relpath": "b.mp3", "size": 4},
        ],
    )
    upload_id = result["upload_id"]
    started = threading.Event()
    release = threading.Event()

    class SlowStream:
        def read(self, _n: int) -> bytes:
            started.set()
            release.wait(5)
            return b""

    first_done = threading.Event()
    second_done = threading.Event()

    def read_first():
        env.manager.receive_chunk(upload_id, "a.mp3", 0, SlowStream())
        first_done.set()

    def read_second():
        env.manager.receive_chunk(upload_id, "b.mp3", 0, b"abcd")
        second_done.set()

    t1 = threading.Thread(target=read_first)
    t2 = threading.Thread(target=read_second)
    t1.start()
    assert started.wait(2)
    t2.start()
    assert second_done.wait(1), "another file's chunk was blocked by a slow body"
    release.set()
    t1.join(2)
    t2.join(2)
    assert first_done.is_set()
    assert env.manager.file_status(upload_id, "b.mp3")["complete"] is True


def test_abort_deletes_staging_and_finish_requires_complete(env):
    result = env.manager.start_session(
        env.library_id,
        env.alice["id"],
        [{"relpath": "a.mp3", "size": 10}],
    )
    upload_id = result["upload_id"]
    env.manager.receive_chunk(upload_id, "a.mp3", 0, b"12345")
    staging = env.staging_root / upload_id
    assert staging.is_dir()

    with pytest.raises(UploadValidationError):
        env.manager.finish_session(upload_id)

    aborted = env.manager.abort_session(upload_id)
    assert aborted["status"] == "aborted"
    assert not staging.exists()


def test_list_open_sessions_and_gc_stale(env):
    first = env.manager.start_session(
        env.library_id,
        env.alice["id"],
        [{"relpath": "one.mp3", "size": 10}],
    )["upload_id"]
    second = env.manager.start_session(
        env.library_id,
        env.alice["id"],
        [{"relpath": "two.mp3", "size": 10}],
    )["upload_id"]
    env.manager.abort_session(second)

    open_ids = [s["upload_id"] for s in env.manager.list_open_sessions(env.library_id)]
    assert open_ids == [first]
    assert env.manager.list_open_sessions("other-lib") == []

    with env.manager._conn() as conn:
        conn.execute(
            "UPDATE upload_sessions SET last_activity = ? WHERE id = ?",
            (0.0, first),
        )
    staging = env.staging_root / first
    assert staging.is_dir()
    assert env.manager.gc_stale_sessions(max_age_days=7) == 1
    assert not staging.exists()
    assert env.manager.get_session(first) is None


# ── routes ────────────────────────────────────────────────────────────────


def _make_app(env: Env, *, user_port: bool = False):
    app = Flask(__name__)
    app.secret_key = env.users.secret_key
    _register_error_handlers(app)
    app.register_blueprint(
        create_api_uploads_blueprint(
            uploads=env.manager, users=env.users, registry=env.registry
        )
    )
    if user_port:
        app.wsgi_app = ReadOnlyMiddleware(app.wsgi_app)
    return app, app.test_client()


def test_route_admin_upload_flow(env):
    app, client = _make_app(env)
    data = b"abcdefghij" * 10
    res = client.post(
        "/api/library/upload/start",
        json={
            "library": env.library_id,
            "files": [{"relpath": "A/song.mp3", "size": len(data)}],
        },
    )
    assert res.status_code == 200
    body = res.get_json()
    assert body["ok"] is True
    assert body["library_id"] == env.library_id
    upload_id = body["upload_id"]
    assert len(upload_id) == 16

    url = f"/api/library/upload/{upload_id}/file?relpath=A/song.mp3"
    res = client.put(url, data=data[:40], headers={"X-Upload-Offset": "0"})
    assert res.status_code == 200
    assert res.get_json()["received"] == 40

    res = client.put(url, data=data[40:], headers={"X-Upload-Offset": "40"})
    assert res.status_code == 200
    assert res.get_json()["complete"] is True

    res = client.get(url)
    assert res.status_code == 200
    assert res.get_json()["status"] == "committed"

    res = client.get(f"/api/library/upload/{upload_id}")
    assert res.status_code == 200
    assert res.get_json()["status"] == "open"

    res = client.get(f"/api/library/uploads?library={env.library_id}")
    assert res.status_code == 200
    assert [s["upload_id"] for s in res.get_json()["sessions"]] == [upload_id]

    res = client.post(f"/api/library/upload/{upload_id}/finish")
    assert res.status_code == 200
    assert res.get_json()["status"] == "closed"
    assert (env.library_dir / "A" / "song.mp3").read_bytes() == data


def test_route_offset_conflict_and_body_too_big(env):
    app, client = _make_app(env)
    res = client.post(
        "/api/library/upload/start",
        json={
            "library": env.library_id,
            "files": [{"relpath": "x.mp3", "size": 10}],
        },
    )
    upload_id = res.get_json()["upload_id"]
    url = f"/api/library/upload/{upload_id}/file?relpath=x.mp3"

    res = client.put(url, data=b"abc", headers={"X-Upload-Offset": "5"})
    assert res.status_code == 409
    body = res.get_json()
    assert body["ok"] is False
    assert body["code"] == "offset_mismatch"
    assert body["received"] == 0

    res = client.put(url, data=b"x" * 20, headers={"X-Upload-Offset": "0"})
    assert res.status_code == 413
    body = res.get_json()
    assert body["ok"] is False
    assert body["code"] == "payload_too_large"

    # Nothing was written by the rejected chunks.
    assert env.manager.file_status(upload_id, "x.mp3")["received"] == 0


def test_route_quota_exceeded_507_and_quota_endpoint(tmp_path):
    env = _start_env(tmp_path, quota_gb=10 * 1024 / (1024**3))
    (env.library_dir).mkdir(parents=True, exist_ok=True)
    (env.library_dir / "existing.mp3").write_bytes(b"x" * 1024)
    app, client = _make_app(env)

    res = client.get(f"/api/library/{env.library_id}/quota")
    assert res.status_code == 200
    body = res.get_json()
    assert body["ok"] is True
    assert body["library_id"] == env.library_id
    assert body["used_bytes"] == 1024
    assert body["quota_bytes"] == env.manager.quota_bytes
    assert body["remaining_bytes"] == env.manager.quota_bytes - 1024
    assert body["max_file_bytes"] == env.manager.max_file_bytes

    res = client.post(
        "/api/library/upload/start",
        json={
            "library": env.library_id,
            "files": [{"relpath": "big.mp3", "size": 20 * 1024}],
        },
    )
    assert res.status_code == 507
    body = res.get_json()
    assert body["ok"] is False
    assert body["code"] == "quota_exceeded"
    assert "quota" in body["error"].lower()


def test_route_unknown_session_404(env):
    app, client = _make_app(env)
    res = client.get("/api/library/upload/deadbeefdeadbeef")
    assert res.status_code == 404
    assert res.get_json() == {
        "ok": False,
        "error": "Upload session not found",
        "code": "upload_not_found",
    }


def test_route_anonymous_401_and_ownership_403_on_user_port(env):
    bob = env.users.create_user("bob", "secret123")
    app, client = _make_app(env, user_port=True)
    payload = {
        "library": env.library_id,
        "files": [{"relpath": "x.mp3", "size": 5}],
    }

    res = client.post("/api/library/upload/start", json=payload)
    assert res.status_code == 401
    assert res.get_json() == {
        "ok": False,
        "error": "Login required",
        "code": "login_required",
    }

    with client.session_transaction() as sess:
        sess["user_id"] = bob["id"]
    res = client.post("/api/library/upload/start", json=payload)
    assert res.status_code == 403
    assert res.get_json()["code"] == "forbidden"

    with client.session_transaction() as sess:
        sess["user_id"] = env.alice["id"]
    res = client.post("/api/library/upload/start", json=payload)
    assert res.status_code == 200
    assert res.get_json()["ok"] is True


def test_route_open_sessions_owner_filter(env):
    bob = env.users.create_user("bob", "secret123")
    alice_session = env.manager.start_session(
        env.library_id,
        env.alice["id"],
        [{"relpath": "alice.mp3", "size": 5}],
    )["upload_id"]
    bob_session = env.manager.start_session(
        env.library_id,
        bob["id"],
        [{"relpath": "bob.mp3", "size": 5}],
    )["upload_id"]
    app, client = _make_app(env)

    res = client.get(f"/api/library/uploads?library={env.library_id}")
    assert res.status_code == 200
    ids = {s["upload_id"] for s in res.get_json()["sessions"]}
    assert ids == {alice_session, bob_session}

    res = client.get(
        f"/api/library/uploads?library={env.library_id}&owner_id={bob['id']}"
    )
    assert [s["upload_id"] for s in res.get_json()["sessions"]] == [bob_session]

    res = client.get(
        f"/api/library/uploads?library={env.library_id}&owner_id=not-an-int"
    )
    assert res.status_code == 400
    assert res.get_json()["code"] == "invalid_request"

    user_app, user_client = _make_app(env, user_port=True)
    with user_client.session_transaction() as sess:
        sess["user_id"] = env.alice["id"]
    res = user_client.get(
        f"/api/library/uploads?library={env.library_id}&owner_id={bob['id']}"
    )
    assert res.status_code == 200
    assert [s["upload_id"] for s in res.get_json()["sessions"]] == [alice_session]


def test_library_used_bytes_cached_and_invalidated_on_commit(env):
    calls = 0
    original = env.manager._compute_library_used_bytes

    def spy(library_id: str) -> int:
        nonlocal calls
        calls += 1
        return original(library_id)

    env.manager._compute_library_used_bytes = spy
    assert env.manager.library_used_bytes(env.library_id) == 0
    assert env.manager.library_used_bytes(env.library_id) == 0
    assert calls == 1

    result = env.manager.start_session(
        env.library_id,
        env.alice["id"],
        [{"relpath": "a.mp3", "size": 4}],
    )
    upload_id = result["upload_id"]
    env.manager.receive_chunk(upload_id, "a.mp3", 0, b"abcd")
    assert env.manager.library_used_bytes(env.library_id) == 4
    assert calls == 2

    # A stale cache entry is bypassed once the TTL expires.
    env.manager.quota_cache_ttl = 0
    (env.library_dir / "external.mp3").write_bytes(b"x" * 6)
    assert env.manager.library_used_bytes(env.library_id) == 10
    assert calls == 3


# ── per-user abuse limits ─────────────────────────────────────────────────


def test_per_user_concurrent_session_limit_resets_on_finish_and_abort(env):
    env.manager.max_concurrent_sessions = 1
    bob = env.users.create_user("bob", "secret123")
    first = env.manager.start_session(
        env.library_id, env.alice["id"], [{"relpath": "one.mp3", "size": 4}]
    )
    with pytest.raises(UploadLimitError) as exc_info:
        env.manager.start_session(
            env.library_id, env.alice["id"], [{"relpath": "two.mp3", "size": 4}]
        )
    assert exc_info.value.status == 429
    assert exc_info.value.code == "upload_session_limit"

    # Another owner's budget is independent.
    bob_session = env.manager.start_session(
        env.library_id, bob["id"], [{"relpath": "bob.mp3", "size": 4}]
    )
    assert bob_session["upload_id"]

    # Abandoning frees the slot.
    env.manager.abort_session(first["upload_id"])
    second = env.manager.start_session(
        env.library_id, env.alice["id"], [{"relpath": "two.mp3", "size": 4}]
    )
    env.manager.receive_chunk(second["upload_id"], "two.mp3", 0, b"abcd")
    env.manager.finish_session(second["upload_id"])

    # Completing also frees the slot.
    third = env.manager.start_session(
        env.library_id, env.alice["id"], [{"relpath": "three.mp3", "size": 4}]
    )
    assert third["upload_id"]


def test_per_user_open_file_limit_and_reset_on_abort(env):
    env.manager.max_open_files = 3
    first = env.manager.start_session(
        env.library_id,
        env.alice["id"],
        [
            {"relpath": "one.mp3", "size": 4},
            {"relpath": "two.mp3", "size": 4},
        ],
    )
    with pytest.raises(UploadLimitError) as exc_info:
        env.manager.start_session(
            env.library_id,
            env.alice["id"],
            [
                {"relpath": "three.mp3", "size": 4},
                {"relpath": "four.mp3", "size": 4},
            ],
        )
    assert exc_info.value.code == "upload_file_limit"

    second = env.manager.start_session(
        env.library_id,
        env.alice["id"],
        [{"relpath": "three.mp3", "size": 4}],
    )
    assert second["upload_id"]

    env.manager.abort_session(first["upload_id"])
    third = env.manager.start_session(
        env.library_id,
        env.alice["id"],
        [
            {"relpath": "four.mp3", "size": 4},
            {"relpath": "five.mp3", "size": 4},
        ],
    )
    assert third["upload_id"]


def test_per_user_bandwidth_limit_isolated_and_recovers(env):
    env.manager.bandwidth_bytes_per_minute = 8
    env.manager.bandwidth_window_seconds = 0.05
    bob = env.users.create_user("bob", "secret123")
    alice_start = env.manager.start_session(
        env.library_id, env.alice["id"], [{"relpath": "a.mp3", "size": 10}]
    )
    upload_id = alice_start["upload_id"]
    assert env.manager.receive_chunk(upload_id, "a.mp3", 0, b"abcd")["received"] == 4
    assert env.manager.receive_chunk(upload_id, "a.mp3", 4, b"efgh")["received"] == 8

    with pytest.raises(UploadLimitError) as exc_info:
        env.manager.receive_chunk(upload_id, "a.mp3", 8, b"ij")
    assert exc_info.value.code == "upload_bandwidth_limit"
    assert exc_info.value.status == 429
    assert exc_info.value.retry_after is not None and exc_info.value.retry_after >= 1
    assert env.manager.file_status(upload_id, "a.mp3")["received"] == 8

    # Another owner is unaffected by alice's budget.
    bob_start = env.manager.start_session(
        env.library_id, bob["id"], [{"relpath": "b.mp3", "size": 4}]
    )
    assert (
        env.manager.receive_chunk(bob_start["upload_id"], "b.mp3", 0, b"wxyz")[
            "complete"
        ]
        is True
    )

    # Once the window slides past the earlier chunks, upload resumes.
    time.sleep(0.08)
    assert env.manager.receive_chunk(upload_id, "a.mp3", 8, b"ij")["complete"] is True


def test_per_user_limits_exempt_legacy_admin_owner_none(env):
    env.manager.max_concurrent_sessions = 1
    env.manager.max_open_files = 1
    env.manager.bandwidth_bytes_per_minute = 1
    first = env.manager.start_session(
        env.library_id,
        None,
        [
            {"relpath": "one.mp3", "size": 4},
            {"relpath": "two.mp3", "size": 4},
        ],
    )
    second = env.manager.start_session(
        env.library_id, None, [{"relpath": "three.mp3", "size": 4}]
    )
    assert second["upload_id"]
    assert (
        env.manager.receive_chunk(first["upload_id"], "one.mp3", 0, b"abcd")[
            "complete"
        ]
        is True
    )


# ── failed-file retry, chunk hashes, drop-pending finish ─────────────────


def _mark_failed(env: Env, upload_id: str, relpath: str, error: str = "boom") -> None:
    with env.manager._conn() as conn:
        conn.execute(
            "UPDATE upload_files SET status = 'failed', error = ? "
            "WHERE session_id = ? AND relpath = ?",
            (error, upload_id, relpath),
        )


def test_failed_file_reset_preserves_offset_and_chunk_retry_succeeds(env):
    content = b"0123456789"
    result = env.manager.start_session(
        env.library_id,
        env.alice["id"],
        [{"relpath": "a.mp3", "size": len(content)}],
    )
    upload_id = result["upload_id"]
    relpath = "a.mp3"
    assert env.manager.receive_chunk(upload_id, relpath, 0, content[:4])["received"] == 4
    _mark_failed(env, upload_id, relpath)

    # Explicit reset keeps the received offset because the part file covers it.
    reset = env.manager.reset_file(upload_id, relpath)
    assert reset["status"] == "uploading"
    assert reset["received"] == 4
    assert reset["error"] is None
    assert reset["complete"] is False

    # Retrying after a failure directly via PUT also auto-resets the file.
    _mark_failed(env, upload_id, relpath)
    done = env.manager.receive_chunk(upload_id, relpath, 4, content[4:])
    assert done["complete"] is True
    assert done["status"] == "committed"
    assert (env.library_dir / relpath).read_bytes() == content


def test_failed_file_reset_rewinds_when_part_file_is_missing(env):
    content = b"0123456789"
    upload_id = env.manager.start_session(
        env.library_id,
        env.alice["id"],
        [{"relpath": "a.mp3", "size": len(content)}],
    )["upload_id"]
    assert env.manager.receive_chunk(upload_id, "a.mp3", 0, content[:4])["received"] == 4
    _mark_failed(env, upload_id, "a.mp3")
    for part in direct_part_files(env.staging_root / upload_id):
        part.unlink()

    reset = env.manager.reset_file(upload_id, "a.mp3")
    assert reset["status"] == "uploading"
    assert reset["received"] == 0

    done = env.manager.receive_chunk(upload_id, "a.mp3", 0, content)
    assert done["complete"] is True
    assert (env.library_dir / "a.mp3").read_bytes() == content


def test_reset_file_rejects_committed_and_unknown(env):
    upload_id = env.manager.start_session(
        env.library_id,
        env.alice["id"],
        [{"relpath": "a.mp3", "size": 4}],
    )["upload_id"]
    env.manager.receive_chunk(upload_id, "a.mp3", 0, b"abcd")
    with pytest.raises(UploadValidationError) as exc_info:
        env.manager.reset_file(upload_id, "a.mp3")
    assert exc_info.value.code == "invalid_state"
    with pytest.raises(Exception) as miss_info:
        env.manager.reset_file(upload_id, "missing.mp3")
    assert getattr(miss_info.value, "code", None) == "upload_not_found"


def test_route_reset_failed_file(env):
    app, client = _make_app(env)
    res = client.post(
        "/api/library/upload/start",
        json={
            "library": env.library_id,
            "files": [{"relpath": "A/song.mp3", "size": 8}],
        },
    )
    upload_id = res.get_json()["upload_id"]
    url = f"/api/library/upload/{upload_id}/file?relpath=A/song.mp3"
    res = client.put(url, data=b"abcd", headers={"X-Upload-Offset": "0"})
    assert res.status_code == 200
    _mark_failed(env, upload_id, "A/song.mp3")

    res = client.post(
        f"/api/library/upload/{upload_id}/file/reset?relpath=A/song.mp3"
    )
    assert res.status_code == 200
    body = res.get_json()
    assert body["ok"] is True
    assert body["status"] == "uploading"
    assert body["received"] == 4
    assert body["error"] is None

    res = client.put(url, data=b"efgh", headers={"X-Upload-Offset": "4"})
    assert res.status_code == 200
    assert res.get_json()["complete"] is True


def test_chunk_hash_verification_accepts_and_rejects(env):
    app, client = _make_app(env)
    content = b"abcdefghij"
    res = client.post(
        "/api/library/upload/start",
        json={
            "library": env.library_id,
            "files": [{"relpath": "h.mp3", "size": len(content)}],
        },
    )
    upload_id = res.get_json()["upload_id"]
    url = f"/api/library/upload/{upload_id}/file?relpath=h.mp3"

    first = content[:4]
    good_hash = hashlib.sha256(first).hexdigest()
    res = client.put(
        url,
        data=first,
        headers={
            "X-Upload-Offset": "0",
            "X-Upload-Chunk-Sha256": good_hash.upper(),
        },
    )
    assert res.status_code == 200
    assert res.get_json()["received"] == 4

    # Wrong digest is rejected without advancing or overwriting the part file.
    res = client.put(
        url,
        data=b"XXXX",
        headers={
            "X-Upload-Offset": "4",
            "X-Upload-Chunk-Sha256": "0" * 64,
        },
    )
    assert res.status_code == 400
    body = res.get_json()
    assert body["ok"] is False
    assert body["code"] == "chunk_hash_mismatch"
    assert body["received"] == 4
    assert env.manager.file_status(upload_id, "h.mp3")["received"] == 4

    # Malformed header is a request validation error.
    res = client.put(
        url,
        data=content[4:],
        headers={"X-Upload-Offset": "4", "X-Upload-Chunk-Sha256": "not-hex"},
    )
    assert res.status_code == 400
    assert res.get_json()["code"] == "invalid_request"

    res = client.put(
        url,
        data=content[4:],
        headers={
            "X-Upload-Offset": "4",
            "X-Upload-Chunk-Sha256": hashlib.sha256(content[4:]).hexdigest(),
        },
    )
    assert res.status_code == 200
    assert res.get_json()["complete"] is True
    assert (env.library_dir / "h.mp3").read_bytes() == content


def test_finish_drop_pending_closes_with_unmatched_files(env):
    upload_id = env.manager.start_session(
        env.library_id,
        env.alice["id"],
        [
            {"relpath": "done.mp3", "size": 4},
            {"relpath": "pending.mp3", "size": 10},
        ],
    )["upload_id"]
    env.manager.receive_chunk(upload_id, "done.mp3", 0, b"abcd")
    env.manager.receive_chunk(upload_id, "pending.mp3", 0, b"1234")

    with pytest.raises(UploadValidationError) as exc_info:
        env.manager.finish_session(upload_id)
    assert exc_info.value.code == "invalid_state"

    finished = env.manager.finish_session(upload_id, drop_pending=True)
    assert finished["status"] == "closed"
    by_path = {f["relpath"]: f for f in finished["files"]}
    assert by_path["done.mp3"]["status"] == "committed"
    assert by_path["pending.mp3"]["status"] == "failed"
    assert by_path["pending.mp3"]["error"] == "Dropped pending upload"
    assert not (env.staging_root / upload_id).exists()


def test_route_finish_drop_pending(env):
    app, client = _make_app(env)
    upload_id = env.manager.start_session(
        env.library_id,
        env.alice["id"],
        [
            {"relpath": "done.mp3", "size": 4},
            {"relpath": "pending.mp3", "size": 10},
        ],
    )["upload_id"]
    env.manager.receive_chunk(upload_id, "done.mp3", 0, b"abcd")

    res = client.post(
        f"/api/library/upload/{upload_id}/finish?drop_pending=maybe"
    )
    assert res.status_code == 400
    assert res.get_json()["code"] == "invalid_request"

    res = client.post(
        f"/api/library/upload/{upload_id}/finish?drop_pending=1"
    )
    assert res.status_code == 200
    body = res.get_json()
    assert body["status"] == "closed"
    statuses = {f["relpath"]: f["status"] for f in body["files"]}
    assert statuses == {"done.mp3": "committed", "pending.mp3": "failed"}


def test_route_per_user_limits_return_429_json_and_reset(env):
    env.manager.max_concurrent_sessions = 1
    env.manager.bandwidth_bytes_per_minute = 4
    app, client = _make_app(env, user_port=True)
    with client.session_transaction() as sess:
        sess["user_id"] = env.alice["id"]
    payload = {
        "library": env.library_id,
        "files": [{"relpath": "a.mp3", "size": 8}],
    }
    res = client.post("/api/library/upload/start", json=payload)
    assert res.status_code == 200
    upload_id = res.get_json()["upload_id"]

    res = client.post("/api/library/upload/start", json=payload)
    assert res.status_code == 429
    body = res.get_json()
    assert body["ok"] is False
    assert body["code"] == "upload_session_limit"

    res = client.post(f"/api/library/upload/{upload_id}/abort")
    assert res.status_code == 200
    res = client.post("/api/library/upload/start", json=payload)
    assert res.status_code == 200
    upload_id = res.get_json()["upload_id"]

    url = f"/api/library/upload/{upload_id}/file?relpath=a.mp3"
    res = client.put(url, data=b"abcd", headers={"X-Upload-Offset": "0"})
    assert res.status_code == 200
    res = client.put(url, data=b"efgh", headers={"X-Upload-Offset": "4"})
    assert res.status_code == 429
    body = res.get_json()
    assert body["ok"] is False
    assert body["code"] == "upload_bandwidth_limit"
    assert int(res.headers["Retry-After"]) >= 1
