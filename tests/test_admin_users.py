"""Admin user management API: list, password reset, user deletion lifecycle."""

from __future__ import annotations

from backend.app import build_app
from backend.services.read_only import ReadOnlyMiddleware
from backend.trackspace_state import TrackspaceState


def _state(tmp_path) -> TrackspaceState:
    return TrackspaceState.create(data_dir=str(tmp_path / "data"))


def _user_port(app):
    original = app.wsgi_app
    app.wsgi_app = ReadOnlyMiddleware(original)

    def restore():
        app.wsgi_app = original

    return restore


def _register(app, username: str, password: str = "hunter2!"):
    client = app.test_client()
    res = client.post(
        "/api/auth/register", json={"username": username, "password": password}
    )
    assert res.status_code == 200, res.get_json()
    return res.get_json()["library_id"]


def test_admin_users_requires_admin_and_lists_library_disk_usage(tmp_path):
    state = _state(tmp_path)
    app = build_app(state)
    try:
        alice_lib = _register(app, "alice")
        client = app.test_client()
        res = client.get("/api/admin/users")
        assert res.status_code == 200
        body = res.get_json()
        assert body["ok"] is True
        alice = next(u for u in body["users"] if u["username"] == "alice")
        assert alice["library"]["id"] == alice_lib
        assert alice["library"]["name"] == "Library"
        assert alice["library"]["visibility"] == "public"
        assert alice["disk_usage"]["used_bytes"] == 0
        assert alice["disk_usage"]["quota_bytes"] > 0

        # Track contents are reflected in disk usage.
        track = tmp_path / "users" / "alice" / "library" / "song.mp3"
        track.write_bytes(b"ID3" + b"x" * 100)
        app.extensions["trackspace_uploads"].invalidate_quota_cache()
        res = client.get("/api/admin/users")
        alice = next(u for u in res.get_json()["users"] if u["username"] == "alice")
        assert alice["disk_usage"]["used_bytes"] == 103

        # Shared user port: GET is admin-gated (403), mutations blocked (403).
        restore = _user_port(app)
        try:
            user_client = app.test_client()
            res = user_client.get("/api/admin/users")
            assert res.status_code == 403
            assert res.get_json()["code"] == "admin_required"
            res = user_client.post(
                f"/api/admin/users/{alice['id']}/password",
                json={"password": "newsecret"},
            )
            assert res.status_code == 403
            res = user_client.delete(f"/api/admin/users/{alice['id']}")
            assert res.status_code == 403
        finally:
            restore()
    finally:
        state.thread_pool.shutdown(wait=False)


def test_admin_password_reset_validates_and_changes_login(tmp_path):
    state = _state(tmp_path)
    app = build_app(state)
    try:
        _register(app, "alice")
        store = app.extensions["trackspace_users"]
        uid = store.get_user_by_username("alice")["id"]
        admin = app.test_client()

        missing = admin.post(f"/api/admin/users/{uid}/password", json={})
        assert missing.status_code == 400
        assert missing.get_json()["field"] == "password"

        short = admin.post(
            f"/api/admin/users/{uid}/password", json={"password": "x"}
        )
        assert short.status_code == 400
        assert short.get_json()["field"] == "password"
        assert short.get_json()["ok"] is False

        unknown = admin.post(
            "/api/admin/users/9999/password", json={"password": "hunter2!"}
        )
        assert unknown.status_code == 404

        ok = admin.post(
            f"/api/admin/users/{uid}/password", json={"password": "newsecret"}
        )
        assert ok.status_code == 200
        assert ok.get_json() == {"ok": True, "user_id": uid}

        client = app.test_client()
        assert (
            client.post(
                "/api/auth/login",
                json={"username": "alice", "password": "hunter2!"},
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/api/auth/login",
                json={"username": "alice", "password": "newsecret"},
            ).status_code
            == 200
        )
    finally:
        state.thread_pool.shutdown(wait=False)


def test_admin_delete_user_archives_home_and_cleans_rows(tmp_path):
    state = _state(tmp_path)
    app = build_app(state)
    try:
        alice_lib = _register(app, "alice")
        _register(app, "bob")
        store = app.extensions["trackspace_users"]
        registry = app.extensions["trackspace_libraries"]
        uploads = app.extensions["trackspace_uploads"]
        alice = store.get_user_by_username("alice")
        uid = alice["id"]

        track = tmp_path / "users" / "alice" / "library" / "Album" / "song.mp3"
        track.parent.mkdir(parents=True, exist_ok=True)
        track.write_bytes(b"ID3" + b"x" * 10)
        session = uploads.start_session(alice_lib, uid, [])
        assert session["upload_id"]
        assert registry.root_ids_for(alice_lib)
        assert registry.library_root_id(alice_lib) is not None

        admin = app.test_client()
        res = admin.delete(f"/api/admin/users/{uid}")
        assert res.status_code == 200, res.get_json()
        body = res.get_json()
        assert body["ok"] is True
        assert body["username"] == "alice"
        assert body["library_id"] == alice_lib
        assert body["archived"] is True
        archive = tmp_path / "users" / body["archived_to"]
        assert body["archived_to"].startswith("_deleted")
        assert (archive / "library" / "Album" / "song.mp3").is_file()
        assert not (tmp_path / "users" / "alice").exists()

        # User, owned library and upload rows are gone; legacy library stays.
        assert store.get_user(uid) is None
        assert store.get_library(alice_lib) is None
        assert store.get_library("legacy") is not None
        assert uploads.get_session(session["upload_id"]) is None
        assert registry.root_ids_for(alice_lib) == []
        # The archived directory is not registered as a live root.
        assert all(
            not str(path).startswith(str(tmp_path / "users" / "_deleted"))
            for path in state.roots.values()
        )
        # Bob and the legacy library survive.
        assert store.get_user_by_username("bob") is not None
        libs = admin.get("/api/libraries").get_json()["libraries"]
        ids = [lib["id"] for lib in libs]
        assert "legacy" in ids and alice_lib not in ids

        # Deleted user can log in? No; signing up the same name works again.
        assert (
            app.test_client()
            .post(
                "/api/auth/login",
                json={"username": "alice", "password": "hunter2!"},
            )
            .status_code
            == 401
        )
        _register(app, "alice")

        assert admin.delete("/api/admin/users/9999").status_code == 404
    finally:
        state.thread_pool.shutdown(wait=False)


def test_admin_delete_user_guards_current_session_and_legacy(tmp_path):
    state = _state(tmp_path)
    app = build_app(state)
    try:
        _register(app, "alice")
        store = app.extensions["trackspace_users"]
        uid = store.get_user_by_username("alice")["id"]

        # Admin port still carries session cookies; deleting yourself is refused.
        admin = app.test_client()
        assert (
            admin.post(
                "/api/auth/login",
                json={"username": "alice", "password": "hunter2!"},
            ).status_code
            == 200
        )
        res = admin.delete(f"/api/admin/users/{uid}")
        assert res.status_code == 409
        assert res.get_json()["code"] == "cannot_delete_current_user"
        assert store.get_user(uid) is not None
        assert (tmp_path / "users" / "alice" / "library").is_dir()

        # A different admin session can delete her.
        other = app.test_client()
        res = other.delete(f"/api/admin/users/{uid}")
        assert res.status_code == 200
        # The now-stale session no longer resolves to a user.
        assert admin.get("/api/auth/session").get_json()["authenticated"] is False
        assert store.get_library("legacy") is not None
    finally:
        state.thread_pool.shutdown(wait=False)
