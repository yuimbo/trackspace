"""``/api/audio`` caps open-ended range requests for buffering proxies."""

from __future__ import annotations

from flask import Flask

from backend.routes.static_audio import (
    MAX_OPEN_RANGE_BYTES,
    _cap_open_range,
    create_static_audio_blueprint,
)


def test_cap_open_range_only_rewrites_open_ended_ranges():
    assert _cap_open_range(None) is None
    assert _cap_open_range("bytes=0-99") is None
    assert _cap_open_range("bytes=-500") is None
    assert _cap_open_range("bytes=0-") == f"bytes=0-{MAX_OPEN_RANGE_BYTES - 1}"
    assert _cap_open_range("bytes=100-") == f"bytes=100-{100 + MAX_OPEN_RANGE_BYTES - 1}"


def test_audio_route_serves_capped_open_range_and_honours_bounded_range(tmp_path):
    audio = tmp_path / "track.mp3"
    total = MAX_OPEN_RANGE_BYTES + 2048
    audio.write_bytes(b"x" * total)
    app = Flask(__name__)
    app.register_blueprint(
        create_static_audio_blueprint(
            dist_dir=str(tmp_path),
            resolve_virtual_path=lambda _rel: str(audio),
        )
    )
    client = app.test_client()

    open_res = client.get("/api/audio/track.mp3", headers={"Range": "bytes=0-"})
    assert open_res.status_code == 206
    assert open_res.headers["Content-Range"] == (
        f"bytes 0-{MAX_OPEN_RANGE_BYTES - 1}/{total}"
    )
    assert len(open_res.data) == MAX_OPEN_RANGE_BYTES
    assert open_res.headers["Accept-Ranges"] == "bytes"

    bounded = client.get("/api/audio/track.mp3", headers={"Range": "bytes=10-19"})
    assert bounded.status_code == 206
    assert bounded.headers["Content-Range"] == f"bytes 10-19/{total}"
    assert len(bounded.data) == 10
