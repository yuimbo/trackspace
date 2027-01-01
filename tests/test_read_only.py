"""Two-port serving: writable admin port, forced read-only user port."""

from __future__ import annotations

from backend.app import build_app
from backend.services.read_only import (
    READ_ONLY_ERROR,
    ReadOnlyMiddleware,
)
from backend.trackspace_state import TrackspaceState


def test_user_port_blocks_writes_while_admin_port_allows_them(tmp_path):
    state = TrackspaceState.create(data_dir=str(tmp_path / "data"))
    try:
        app = build_app(state)
        client = app.test_client()
        lib = tmp_path / "lib"
        (lib / "Album").mkdir(parents=True)

        # Admin port (unwrapped app): writable, reports read_only false.
        assert client.get("/api/settings/read-only").get_json() == {
            "ok": True,
            "read_only": False,
        }
        res = client.post("/api/roots/add", json={"path": str(lib)})
        assert res.status_code == 200
        # Admin-only supervised routes remain reachable (no head installed yet:
        # compare answers 400, export answers 404 — neither is a 403 block).
        res = client.post("/api/supervised/compare")
        assert res.status_code == 400
        res = client.get("/api/supervised/export")
        assert res.status_code == 404

        # User port: the server wraps only this WSGI app in ReadOnlyMiddleware.
        original = app.wsgi_app
        app.wsgi_app = ReadOnlyMiddleware(original)
        try:
            assert client.get("/api/settings/read-only").get_json() == {
                "ok": True,
                "read_only": True,
            }

            res = client.post("/api/tracks/move", json={"paths": [], "dest": ""})
            assert res.status_code == 403
            assert res.get_json() == {"ok": False, "error": READ_ONLY_ERROR}
            res = client.post("/api/roots/add", json={"path": str(tmp_path)})
            assert res.status_code == 403

            # Critical RCE-adjacent compare POST and head export GET are blocked.
            res = client.post("/api/supervised/compare")
            assert res.status_code == 403
            assert res.get_json() == {"ok": False, "error": READ_ONLY_ERROR}
            res = client.get("/api/supervised/export")
            assert res.status_code == 403
            assert res.get_json() == {"ok": False, "error": READ_ONLY_ERROR}

            # Read-only POST allowlist and GETs still reach their routes.
            res = client.post("/api/tracks/centroid", json={"paths": []})
            assert res.status_code != 403
            assert client.get("/api/folders").status_code == 200
        finally:
            app.wsgi_app = original

        # Admin stays writable after the user-port request.
        res = client.post("/api/roots/remove", json={"root_id": next(iter(state.roots))})
        assert res.status_code == 200
    finally:
        state.thread_pool.shutdown(wait=False)
