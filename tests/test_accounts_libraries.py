"""Accounts, sessions, library visibility and per-library upload isolation."""

from __future__ import annotations

import os
import shutil
import pytest

from backend.app import build_app
from backend.jobs import KIND_INGEST
from backend.services.access import (
    can_manage_library,
    can_view_library,
    principal,
)
from backend.services.library_registry import LibraryRegistry
from backend.services.read_only import ReadOnlyMiddleware
from backend.services.roots_registry import ROLE_EXTERNAL
from backend.services.users import (
    UserStore,
    UserValidationError,
    UsernameTakenError,
    hash_password,
    validate_password,
    validate_username,
    verify_password,
)
from backend.trackspace_state import TrackspaceState


def _state(tmp_path) -> TrackspaceState:
    return TrackspaceState.create(data_dir=str(tmp_path / "data"))


def _user_port(app):
    """Install the user-port middleware and return a restore callback."""
    original = app.wsgi_app
    app.wsgi_app = ReadOnlyMiddleware(original)

    def restore():
        app.wsgi_app = original

    return restore


def test_password_hash_is_salted_and_peppered(tmp_path):
    store = UserStore(str(tmp_path / "data"))
    h1 = hash_password("correct horse", store.pepper)
    h2 = hash_password("correct horse", store.pepper)
    assert h1 != h2  # fresh salt
    assert "correct horse" not in h1
    assert verify_password("correct horse", h1, store.pepper)
    assert not verify_password("wrong", h1, store.pepper)
    assert not verify_password("correct horse", h1, "other-pepper")


def test_secret_file_persists_across_store_instances(tmp_path):
    a = UserStore(str(tmp_path / "data"))
    b = UserStore(str(tmp_path / "data"))
    assert a.pepper == b.pepper
    assert a.secret_key == b.secret_key
    secret_path = tmp_path / "data" / "auth_secret.json"
    assert secret_path.exists()
    assert os.stat(secret_path).st_mode & 0o077 == 0


def test_username_and_password_validation(tmp_path):
    store = UserStore(str(tmp_path / "data"))
    u = store.create_user("Alice_1", "hunter2!")
    assert u["username"] == "Alice_1"
    assert u["library_id"]
    with pytest.raises(UsernameTakenError):
        store.create_user("alice_1", "another!")
    with pytest.raises(UserValidationError):
        validate_username("admin")
    with pytest.raises(UserValidationError):
        validate_username("a")
    with pytest.raises(UserValidationError):
        validate_password("short")
    assert store.authenticate("alice_1", "hunter2!") is not None
    assert store.authenticate("alice_1", "nope") is None
    assert store.authenticate("nobody", "hunter2!") is None


def test_auth_session_and_library_visibility_api(tmp_path):
    state = _state(tmp_path)
    app = build_app(state)
    try:
        legacy = tmp_path / "legacy"
        legacy.mkdir()
        registry = app.extensions["trackspace_libraries"]
        app.test_client().post("/api/roots/add", json={"path": str(legacy)})

        restore = _user_port(app)
        try:
            anon = app.test_client()
            anon_libs = anon.get("/api/libraries").get_json()
            ids = [l["id"] for l in anon_libs["libraries"]]
            assert "legacy" in ids
            assert anon.get("/api/auth/session").get_json()["authenticated"] is False
            # Anonymous write on the user port is rejected (or 401 on allowed route)
            res = anon.post(
                "/api/library/upload/start",
                json={"files": [{"relpath": "a.mp3", "size": 10}]},
            )
            assert res.status_code in (401, 403)

            alice = app.test_client()
            res = alice.post(
                "/api/auth/register",
                json={"username": "alice", "password": "hunter2!"},
            )
            assert res.status_code == 200
            alice_lib = res.get_json()["library_id"]
            assert res.get_json()["authenticated"] is True
            assert (tmp_path / "users" / "alice" / "library").is_dir()

            bob = app.test_client()
            res = bob.post(
                "/api/auth/register",
                json={"username": "bob", "password": "hunter2!"},
            )
            bob_lib = res.get_json()["library_id"]

            # Default visibility is public: bob sees alice's library.
            bob_libs = bob.get("/api/libraries").get_json()["libraries"]
            assert alice_lib in [l["id"] for l in bob_libs]
            entry = next(l for l in bob_libs if l["id"] == alice_lib)
            assert entry["visibility"] == "public" and entry["owner"] == "alice"

            # Owners can rename their library; others cannot.
            res = alice.post(
                f"/api/libraries/{alice_lib}/rename",
                json={"name": "  Alice's mixes  "},
            )
            assert res.status_code == 200
            assert res.get_json()["name"] == "Alice's mixes"
            assert (
                bob.post(
                    f"/api/libraries/{alice_lib}/rename",
                    json={"name": "Hijacked"},
                ).status_code
                == 403
            )
            assert (
                alice.post(
                    f"/api/libraries/{alice_lib}/rename",
                    json={"name": "   "},
                ).status_code
                == 400
            )
            assert (
                alice.post(
                    f"/api/libraries/{alice_lib}/rename",
                    json={"name": "x" * 61},
                ).status_code
                == 400
            )
            renamed = next(
                l
                for l in alice.get("/api/libraries").get_json()["libraries"]
                if l["id"] == alice_lib
            )
            assert renamed["name"] == "Alice's mixes"

            # Alice makes her library private.
            res = alice.post(
                f"/api/libraries/{alice_lib}/visibility",
                json={"visibility": "private"},
            )
            assert res.status_code == 200
            # Bob cannot toggle or see it; anonymous cannot see it.
            assert bob.post(
                f"/api/libraries/{alice_lib}/visibility",
                json={"visibility": "public"},
            ).status_code == 403
            bob_ids = [l["id"] for l in bob.get("/api/libraries").get_json()["libraries"]]
            assert alice_lib not in bob_ids
            anon_ids = [
                l["id"] for l in anon.get("/api/libraries").get_json()["libraries"]
            ]
            assert alice_lib not in anon_ids
            # Requesting a hidden library explicitly is a 404 (no existence leak).
            assert bob.get(f"/api/folders?library={alice_lib}").status_code == 404
            # Alice still sees her own private library.
            alice_ids = [
                l["id"] for l in alice.get("/api/libraries").get_json()["libraries"]
            ]
            assert alice_lib in alice_ids

            # Logout / login roundtrip.
            assert alice.post("/api/auth/logout").status_code == 200
            assert alice.get("/api/auth/session").get_json()["authenticated"] is False
            res = alice.post(
                "/api/auth/login",
                json={"username": "alice", "password": "bad-password"},
            )
            assert res.status_code == 401
            res = alice.post(
                "/api/auth/login",
                json={"username": "alice", "password": "hunter2!"},
            )
            assert res.status_code == 200

            # Bob's folders view is scoped to his own library root only; he
            # never sees the legacy roots or alice's library tree.
            bob_roots = bob.get(f"/api/folders?library={bob_lib}").get_json()["roots"]
            assert len(bob_roots) == 1
            assert bob_roots[0]["root_id"] == registry.root_ids_for(bob_lib)[0]
            assert "abs_path" not in bob_roots[0]
            assert str(legacy) not in str(bob_roots)
        finally:
            restore()

        # Admin port sees every library, private included, and keeps legacy
        # roots.json persistence free of user roots.
        admin = app.test_client()
        all_ids = [l["id"] for l in admin.get("/api/libraries").get_json()["libraries"]]
        assert "legacy" in all_ids and "alice" not in all_ids and alice_lib in all_ids
        legacy_roots = admin.get("/api/folders").get_json()["roots"]
        assert [r["root_id"] for r in legacy_roots] == registry.legacy_root_ids()
        # Legacy virtual paths/root ids are untouched by adding user libraries.
        assert str(legacy) in state.roots.values()
        assert [r["abs_path"] for r in legacy_roots] == [str(legacy)]
        # roots.json (if written) contains no user library path.
        from backend.services.roots_registry import save_roots_state

        path = tmp_path / "roots_check.json"
        legacy_ids = registry.legacy_root_ids()
        save_roots_state(
            {rid: state.roots[rid] for rid in legacy_ids if rid in state.roots},
            str(path),
            root_roles={
                rid: state.root_roles[rid]
                for rid in legacy_ids
                if rid in state.root_roles
            },
        )
        text = path.read_text()
        assert "legacy" in text and str(tmp_path / "users") not in text
    finally:
        state.thread_pool.shutdown(wait=False)


def test_legacy_roots_stay_scoped_when_user_libraries_exist(tmp_path):
    state = _state(tmp_path)
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "a.mp3").write_bytes(b"ID3")
    state.roots["r1"] = str(legacy)
    app = build_app(state)
    try:
        users = app.extensions["trackspace_users"]
        registry = app.extensions["trackspace_libraries"]
        users.create_user("carol", "hunter2!")
        registry.register_user_libraries()
        assert registry.root_ids_for("legacy") == ["r1"]
        assert set(registry.root_ids_for("legacy")) == {"r1"}
        # The user library root is registered with a different library id.
        lib = users.library_for_owner(users.get_user_by_username("carol")["id"])
        root_ids = registry.root_ids_for(lib["id"])
        assert len(root_ids) == 1 and root_ids[0] != "r1"
        # Legacy listing is unchanged.
        client = app.test_client()
        body = client.get("/api/tracks").get_json()
        assert [t["path"] for t in body] == ["r1/a.mp3"]
        # The user library is a distinct root and resolves to the user's dir.
        user_root_id = root_ids[0]
        assert state.roots[user_root_id].endswith(os.path.join("users", "carol", "library"))
    finally:
        state.thread_pool.shutdown(wait=False)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_upload_through_user_port_enqueues_ingest_and_commits_files(tmp_path):
    state = _state(tmp_path)
    app = build_app(state)
    try:
        restore = _user_port(app)
        try:
            alice = app.test_client()
            res = alice.post(
                "/api/auth/register",
                json={"username": "alice", "password": "hunter2!"},
            )
            assert res.status_code == 200
            lib_id = res.get_json()["library_id"]
            start = alice.post(
                "/api/library/upload/start",
                json={
                    "library": lib_id,
                    "files": [
                        {"relpath": "Album/02 song.wav", "size": 44000},
                        {"relpath": "notes.txt", "size": 4},
                    ],
                },
            )
            assert start.status_code == 200, start.get_json()
            body = start.get_json()
            assert [f["relpath"] for f in body["accepted"]] == ["Album/02 song.wav"]
            assert body["rejected"] and body["rejected"][0]["relpath"] == "notes.txt"

            # Wrong offset is a resumable 409 with the server's received count.
            res = alice.put(
                f"/api/library/upload/{body['upload_id']}/file?relpath=Album/02%20song.wav&library={lib_id}",
                data=b"x" * 10,
                headers={"X-Upload-Offset": "5"},
            )
            assert res.status_code == 409 and res.get_json()["received"] == 0

            res = alice.put(
                f"/api/library/upload/{body['upload_id']}/file?relpath=Album/02%20song.wav&library={lib_id}",
                data=b"RIFF" + b"\x00" * (44000 - 4),
                headers={"X-Upload-Offset": "0"},
            )
            assert res.status_code == 200, res.get_json()
            assert res.get_json()["complete"] is True
            assert res.get_json()["status"] == "committed"

            committed = (
                tmp_path / "users" / "alice" / "library" / "Album" / "02 song.wav"
            )
            assert committed.is_file()
            # Commit enqueued the durable ingest job (ffmpeg conversion happens
            # in the worker; not started in this test).
            jobs = state.job_queue.claim(KIND_INGEST, limit=5)
            assert jobs and jobs[0].path
            assert jobs[0].payload.get("library") == lib_id

            # Finish/status endpoints work and the upload is visible to the owner.
            res = alice.post(
                f"/api/library/upload/{body['upload_id']}/finish?library={lib_id}"
            )
            assert res.status_code == 200, res.get_json()

            # Another user cannot see or touch alice's private library upload.
            bob = app.test_client()
            bob.post(
                "/api/auth/register",
                json={"username": "bob", "password": "hunter2!"},
            )
            alice.post(
                f"/api/libraries/{lib_id}/visibility",
                json={"visibility": "private"},
            )
            res = bob.get(f"/api/library/upload/{body['upload_id']}")
            assert res.status_code in (403, 404)
        finally:
            restore()
    finally:
        state.thread_pool.shutdown(wait=False)


def test_legacy_admin_collection_is_a_library_for_admin_and_public(tmp_path):
    """The pre-existing admin roots are listed as the `legacy` admin library."""
    lib = tmp_path / "old-collection"
    (lib / "Old Album").mkdir(parents=True)
    (lib / "Old Album" / "old.mp3").write_bytes(b"ID3")
    state = _state(tmp_path)
    state.roots["r1"] = str(lib)
    app = build_app(state)
    try:
        admin = app.test_client()
        libs = admin.get("/api/libraries").get_json()["libraries"]
        entry = next((l for l in libs if l["id"] == "legacy"), None)
        assert entry is not None
        assert entry["owner"] == "admin"
        assert entry["is_legacy"] is True
        assert entry["visibility"] == "public"
        assert entry["can_manage"] is True
        # Selecting the legacy library shows its previous roots/tracks.
        folders = admin.get("/api/folders?library=legacy").get_json()["roots"]
        assert [r["root_id"] for r in folders] == ["r1"]
        tracks = admin.get("/api/tracks?library=legacy").get_json()
        assert [t["path"] for t in tracks] == ["r1/Old Album/old.mp3"]

        restore = _user_port(app)
        try:
            anon = app.test_client()
            anon_libs = anon.get("/api/libraries").get_json()["libraries"]
            legacy = next(l for l in anon_libs if l["id"] == "legacy")
            assert legacy["owner"] == "admin"
            assert legacy["visibility"] == "public"
            assert legacy["can_manage"] is False
            anon_tracks = anon.get("/api/tracks?library=legacy").get_json()
            assert [t["path"] for t in anon_tracks] == ["r1/Old Album/old.mp3"]

        finally:
            restore()
        # Admin hides the admin library: anonymous loses it, admin keeps it.
        res = admin.post(
            "/api/libraries/legacy/visibility",
            json={"visibility": "private"},
        )
        assert res.status_code == 200, res.get_json()
        assert "legacy" in [
            l["id"] for l in admin.get("/api/libraries").get_json()["libraries"]
        ]
        restore = _user_port(app)
        try:
            anon = app.test_client()
            assert "legacy" not in [
                l["id"] for l in anon.get("/api/libraries").get_json()["libraries"]
            ]
            assert anon.get("/api/folders?library=legacy").status_code == 404
        finally:
            restore()
    finally:
        state.thread_pool.shutdown(wait=False)


def test_legacy_admin_upload_registers_a_library_root(tmp_path):
    """With no configured roots, uploading on the admin library creates one."""
    state = _state(tmp_path)
    app = build_app(state)
    registry = app.extensions["trackspace_libraries"]
    try:
        admin = app.test_client()
        assert registry.root_ids_for("legacy") == []
        res = admin.post(
            "/api/library/upload/start",
            json={
                "library": "legacy",
                "files": [{"relpath": "New Album/song.mp3", "size": 7}],
            },
        )
        assert res.status_code == 200, res.get_json()
        upload_id = res.get_json()["upload_id"]
        res = admin.put(
            f"/api/library/upload/{upload_id}/file?relpath=New%20Album/song.mp3",
            data=b"ID3fake",
            headers={"X-Upload-Offset": "0"},
        )
        assert res.status_code == 200 and res.get_json()["complete"] is True

        admin_root_ids = registry.root_ids_for("legacy")
        assert len(admin_root_ids) == 1
        admin_root = state.roots[admin_root_ids[0]]
        assert admin_root == str(tmp_path / "users" / "admin" / "library")
        assert (tmp_path / "users" / "admin" / "library" / "New Album" / "song.mp3").is_file()
        # The new root is persisted in roots.json and visible as a library root.
        folders = admin.get("/api/folders?library=legacy").get_json()["roots"]
        assert [r["root_id"] for r in folders] == admin_root_ids
        assert (tmp_path / "data" / "roots.json").is_file()
        assert "users" in (tmp_path / "data" / "roots.json").read_text()
        tracks = admin.get("/api/tracks?library=legacy").get_json()
        assert tracks and tracks[0]["filename"] == "song.mp3"
    finally:
        state.thread_pool.shutdown(wait=False)


def test_external_roots_hidden_from_other_viewers(tmp_path):
    """A public library's external roots are only visible to its owner."""
    legacy = tmp_path / "legacy"
    external = tmp_path / "external"
    legacy.mkdir()
    external.mkdir()
    (legacy / "A.mp3").write_bytes(b"ID3")
    (external / "B.mp3").write_bytes(b"ID3")
    state = _state(tmp_path)
    state.roots["r1"] = str(legacy)
    state.roots["r2"] = str(external)
    state.root_roles["r2"] = ROLE_EXTERNAL
    app = build_app(state)
    try:
        admin = app.test_client()
        admin_roots = admin.get("/api/folders?library=legacy").get_json()["roots"]
        assert {r["root_id"] for r in admin_roots} == {"r1", "r2"}
        admin_tracks = admin.get("/api/tracks?library=legacy").get_json()
        assert {t["path"] for t in admin_tracks} == {"r1/A.mp3", "r2/B.mp3"}
        admin_status = admin.get("/api/embeddings/status?library=legacy").get_json()
        assert admin_status["tracks_total"] == 2

        restore = _user_port(app)
        try:
            anon = app.test_client()
            anon_roots = anon.get("/api/folders?library=legacy").get_json()["roots"]
            assert [r["root_id"] for r in anon_roots] == ["r1"]
            assert anon.get("/api/folders?library=legacy&root=r2").status_code == 404
            anon_tracks = anon.get("/api/tracks?library=legacy").get_json()
            assert [t["path"] for t in anon_tracks] == ["r1/A.mp3"]
            assert (
                anon.get("/api/tracks?library=legacy&folder=r2").status_code
                == 404
            )
            assert anon.get("/api/audio/r2/B.mp3").status_code == 404
            assert anon.get("/api/audio/r1/A.mp3").status_code == 200
            anon_status = anon.get(
                "/api/embeddings/status?library=legacy"
            ).get_json()
            assert anon_status["tracks_total"] == 1
            html = anon.get("/partials/folder-tree?library=legacy").get_data(
                as_text=True
            )
            assert 'data-root-id="r1"' in html
            assert 'data-root-id="r2"' not in html

            bob = app.test_client()
            res = bob.post(
                "/api/auth/register",
                json={"username": "bob", "password": "hunter2!"},
            )
            assert res.status_code == 200
            bob_tracks = bob.get("/api/tracks?library=legacy").get_json()
            assert [t["path"] for t in bob_tracks] == ["r1/A.mp3"]
        finally:
            restore()
    finally:
        state.thread_pool.shutdown(wait=False)


def test_library_owner_still_sees_own_external_roots(tmp_path):
    """The owner of a shared library keeps seeing its external roots."""
    state = _state(tmp_path)
    app = build_app(state)
    try:
        restore = _user_port(app)
        try:
            alice = app.test_client()
            res = alice.post(
                "/api/auth/register",
                json={"username": "alice", "password": "hunter2!"},
            )
            assert res.status_code == 200
            alice_lib = res.get_json()["library_id"]
            registry = app.extensions["trackspace_libraries"]
            lib_root = registry.library_root_id(alice_lib)
            assert lib_root is not None
            (tmp_path / "users" / "alice" / "library" / "Y.mp3").write_bytes(b"ID3")
            ext_dir = tmp_path / "alice-external"
            ext_dir.mkdir()
            (ext_dir / "X.mp3").write_bytes(b"ID3")
            state.roots["alice-ext"] = str(ext_dir)
            registry.root_library["alice-ext"] = alice_lib
            state.root_roles["alice-ext"] = ROLE_EXTERNAL

            alice_roots = alice.get(
                f"/api/folders?library={alice_lib}"
            ).get_json()["roots"]
            assert {r["root_id"] for r in alice_roots} == {lib_root, "alice-ext"}
            alice_tracks = alice.get(f"/api/tracks?library={alice_lib}").get_json()
            assert {t["path"] for t in alice_tracks} == {
                f"{lib_root}/Y.mp3",
                "alice-ext/X.mp3",
            }

            bob = app.test_client()
            bob.post(
                "/api/auth/register",
                json={"username": "bob", "password": "hunter2!"},
            )
            bob_roots = bob.get(
                f"/api/folders?library={alice_lib}"
            ).get_json()["roots"]
            assert [r["root_id"] for r in bob_roots] == [lib_root]
            bob_tracks = bob.get(f"/api/tracks?library={alice_lib}").get_json()
            assert [t["path"] for t in bob_tracks] == [f"{lib_root}/Y.mp3"]
        finally:
            restore()
    finally:
        state.thread_pool.shutdown(wait=False)


def test_missing_fingerprint_is_negative_cached(tmp_path, monkeypatch):
    """A file fpcalc cannot decode is not re-probed on every library load."""
    from backend import app as app_mod

    lib = tmp_path / "lib"
    lib.mkdir()
    track = lib / "bad.wav"
    track.write_bytes(b"RIFF-not-really-audio")
    state = _state(tmp_path)
    state.roots["r1"] = str(lib)
    calls: list[str] = []
    monkeypatch.setattr(
        app_mod,
        "compute_fingerprint",
        lambda path: calls.append(path) or None,
    )
    monkeypatch.setattr(app_mod, "read_all", lambda path: {"metadata_version": 2})
    app = build_app(state)
    try:
        client = app.test_client()
        first = client.get("/api/tracks?library=legacy").get_json()
        assert len(calls) == 1
        assert first[0]["fingerprint"] is None
        second = client.get("/api/tracks?library=legacy").get_json()
        assert len(calls) == 1  # negative result cached for the same mtime
        assert second == first
    finally:
        state.thread_pool.shutdown(wait=False)


def test_auth_error_shape_rules_and_throttle_headers(tmp_path):
    """Login/signup failures carry field/code hints, rules and Retry-After."""
    from backend.routes import api_auth

    api_auth._login_failures.clear()
    state = _state(tmp_path)
    app = build_app(state)
    try:
        client = app.test_client()
        rules = client.get("/api/libraries").get_json()["auth_rules"]
        assert rules["password_min"] == 6
        assert rules["username_max"] == 32
        assert rules["reserved_username"] == "admin"

        bad_name = client.post(
            "/api/auth/register", json={"username": "a", "password": "hunter2!"}
        )
        assert bad_name.status_code == 400
        body = bad_name.get_json()
        assert body["field"] == "username" and body["ok"] is False

        short_pw = client.post(
            "/api/auth/register", json={"username": "alice", "password": "x"}
        )
        assert short_pw.status_code == 400
        assert short_pw.get_json()["field"] == "password"

        created = client.post(
            "/api/auth/register", json={"username": "alice", "password": "hunter2!"}
        )
        assert created.status_code == 200
        duplicate = app.test_client().post(
            "/api/auth/register", json={"username": "alice", "password": "hunter2!"}
        )
        assert duplicate.status_code == 409
        dup_body = duplicate.get_json()
        assert dup_body["field"] == "username"
        assert dup_body["code"] == "username_taken"

        for _ in range(api_auth._LOGIN_MAX_FAILURES):
            res = app.test_client().post(
                "/api/auth/login", json={"username": "alice", "password": "wrong"}
            )
            assert res.status_code == 401
            assert res.get_json()["code"] == "invalid_credentials"
        throttled = app.test_client().post(
            "/api/auth/login", json={"username": "alice", "password": "hunter2!"}
        )
        assert throttled.status_code == 429
        assert throttled.get_json()["code"] == "rate_limited"
        assert throttled.headers.get("Retry-After") == "60"
        api_auth._login_failures.clear()
    finally:
        state.thread_pool.shutdown(wait=False)


def test_library_rename_rejects_duplicate_names_per_owner(tmp_path):
    state = _state(tmp_path)
    app = build_app(state)
    try:
        alice = app.test_client()
        res = alice.post(
            "/api/auth/register", json={"username": "alice", "password": "hunter2!"}
        )
        lib_id = res.get_json()["library_id"]
        store = app.extensions["trackspace_libraries"].users
        # Add a second library for the same owner to exercise the uniqueness check.
        now = __import__("time").time()
        owner_id = store.get_library(lib_id)["owner_id"]
        with store._conn() as conn:
            conn.execute(
                "INSERT INTO libraries (id, owner_id, name, visibility, created_at) "
                "VALUES (?, ?, ?, 'public', ?)",
                ("lib-second", owner_id, "Second", now),
            )
        clash = alice.post(
            f"/api/libraries/{lib_id}/rename", json={"name": "second"}
        )
        assert clash.status_code == 409
        body = clash.get_json()
        assert body["ok"] is False and body["field"] == "name"
        # Same name on a different owner's library is still allowed.
        bob = app.test_client()
        bob.post("/api/auth/register", json={"username": "bob", "password": "hunter2!"})
        bob_lib = bob.get("/api/libraries").get_json()["default_library_id"]
        res = bob.post(
            f"/api/libraries/{bob_lib}/rename", json={"name": "Alice's library"}
        )
        assert res.status_code == 200
        # Logout clears the session completely.
        assert alice.post("/api/auth/logout").get_json()["authenticated"] is False
        assert alice.get("/api/auth/session").get_json()["authenticated"] is False
    finally:
        state.thread_pool.shutdown(wait=False)
