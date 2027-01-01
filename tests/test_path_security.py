"""Path containment and audio route file-type restrictions."""

from __future__ import annotations

import os

import pytest
from flask import Flask
from werkzeug.exceptions import Forbidden

from backend.routes.static_audio import create_static_audio_blueprint
from backend.services.virtual_paths import resolve_virtual_path


def _audio_client(tmp_path, roots):
    app = Flask(__name__)
    app.register_blueprint(
        create_static_audio_blueprint(
            dist_dir=str(tmp_path),
            resolve_virtual_path=lambda rel: resolve_virtual_path(rel, roots),
        )
    )
    return app.test_client()


def test_audio_route_serves_audio_extensions_with_mime_types(tmp_path):
    root = tmp_path / "music"
    root.mkdir()
    cases = [
        ("track.mp3", "audio/mpeg"),
        ("track.flac", "audio/flac"),
        ("track.wav", "audio/wav"),
        ("track.m4a", "audio/mp4"),
        ("track.aiff", "audio/aiff"),
        ("track.opus", "audio/opus"),
        ("TRACK.MP3", "audio/mpeg"),
    ]
    for name, _ in cases:
        (root / name).write_bytes(b"0123456789")
    client = _audio_client(tmp_path, {"m": str(root)})

    for name, mime in cases:
        ok = client.get(f"/api/audio/m/{name}")
        assert ok.status_code == 200, name
        assert ok.headers["Content-Type"].startswith(mime), name

        ranged = client.get(
            f"/api/audio/m/{name}", headers={"Range": "bytes=0-"}
        )
        assert ranged.status_code == 206, name
        assert ranged.headers["Content-Type"].startswith(mime), name


def test_audio_route_rejects_non_audio_under_root(tmp_path):
    root = tmp_path / "music"
    root.mkdir()
    (root / "track.mp3").write_bytes(b"audio")
    for name in ("notes.txt", ".DS_Store", "program.exe", "doc.pdf", "data.csv"):
        (root / name).write_bytes(b"junk")
    client = _audio_client(tmp_path, {"m": str(root)})

    assert client.get("/api/audio/m/track.mp3").status_code == 200
    for name in ("notes.txt", ".DS_Store", "program.exe", "doc.pdf", "data.csv"):
        assert client.get(f"/api/audio/m/{name}").status_code == 404, name


def test_resolve_virtual_path_rejects_traversal(tmp_path):
    root = tmp_path / "music"
    root.mkdir()
    (root / "track.mp3").write_bytes(b"audio")
    roots = {"m": str(root)}
    assert resolve_virtual_path("m/track.mp3", roots) == str(root / "track.mp3")
    with pytest.raises(Forbidden):
        resolve_virtual_path("m/../outside.mp3", roots)


def test_resolve_virtual_path_rejects_symlink_escape(tmp_path):
    root = tmp_path / "music"
    root.mkdir()
    outside = tmp_path / "outside.mp3"
    outside.write_bytes(b"secret")
    link = root / "escape.mp3"
    os.symlink(outside, link)
    roots = {"m": str(root)}

    with pytest.raises(Forbidden):
        resolve_virtual_path("m/escape.mp3", roots)

    client = _audio_client(tmp_path, roots)
    assert client.get("/api/audio/m/escape.mp3").status_code == 403


def test_resolve_virtual_path_rejects_symlink_dir_escape(tmp_path):
    root = tmp_path / "music"
    root.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (outside_dir / "leak.mp3").write_bytes(b"secret")
    os.symlink(outside_dir, root / "linkdir")
    roots = {"m": str(root)}

    with pytest.raises(Forbidden):
        resolve_virtual_path("m/linkdir/leak.mp3", roots)


def test_resolve_virtual_path_allows_symlink_within_root(tmp_path):
    root = tmp_path / "music"
    root.mkdir()
    target = root / "real.mp3"
    target.write_bytes(b"audio")
    os.symlink(target, root / "alias.mp3")
    roots = {"m": str(root)}

    assert resolve_virtual_path("m/alias.mp3", roots) == str(root / "alias.mp3")
