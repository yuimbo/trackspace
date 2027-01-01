"""Security tests for supervised head loading and upload temp-file handling."""

from __future__ import annotations

import builtins
import io
import os
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from flask import Flask

from backend.embeddings import supervised as sup
from backend.routes import api_supervised
from backend.routes.api_supervised import create_api_supervised_blueprint


def _bundle(*, centroids=None):
    return {
        "format": sup.HEAD_BUNDLE_FORMAT,
        "format_version": sup.HEAD_BUNDLE_VERSION,
        "state_dict": {},
        "in_dim": 2,
        "hidden_dim": 4,
        "out_dim": 2,
        "meta": {
            "run_id": 1,
            "class_names": ["Root/A", "Root/B"],
            "input_sources": ["maest"],
            "source_versions": {"maest": 1},
        },
        "centroids": (
            np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
            if centroids is None
            else centroids
        ),
    }


def _probe_payload():
    import builtins as _b

    _b._supervised_rce_probe = True


class _Exploit:
    def __reduce__(self):
        # If unpickled, this sets a flag on builtins.
        return (_probe_payload, ())


def test_malicious_pickle_is_rejected_without_executing(tmp_path):
    payload = str(tmp_path / "evil.pt")
    torch.save(_Exploit(), payload)
    if hasattr(builtins, "_supervised_rce_probe"):
        delattr(builtins, "_supervised_rce_probe")
    try:
        with pytest.raises(ValueError):
            sup.read_head_bundle(payload)
        assert not hasattr(builtins, "_supervised_rce_probe")
    finally:
        if hasattr(builtins, "_supervised_rce_probe"):
            delattr(builtins, "_supervised_rce_probe")


def test_malicious_pickle_rejected_by_load_head(tmp_path):
    torch.save(_Exploit(), tmp_path / sup.HEAD_FILENAME)
    (tmp_path / sup.META_FILENAME).write_text("{}", encoding="utf-8")
    if hasattr(builtins, "_supervised_rce_probe"):
        delattr(builtins, "_supervised_rce_probe")
    try:
        assert sup.load_head(str(tmp_path)) is None
        assert not hasattr(builtins, "_supervised_rce_probe")
    finally:
        if hasattr(builtins, "_supervised_rce_probe"):
            delattr(builtins, "_supervised_rce_probe")


def test_valid_bundle_with_numpy_centroids_roundtrips(tmp_path):
    path = str(tmp_path / "head.pt")
    bundle = _bundle()
    sup.write_head_bundle(path, bundle)
    read = sup.read_head_bundle(path)
    assert read["format"] == sup.HEAD_BUNDLE_FORMAT
    np.testing.assert_allclose(
        read["centroids"], bundle["centroids"], atol=1e-6
    )
    out = sup.compare_heads(read, read)
    assert out["compatible"] is True
    assert out["mean_cosine"] == pytest.approx(1.0)


def test_load_head_reads_numpy_centroids_from_installed_format(tmp_path):
    sup.save_head(
        str(tmp_path), {}, {
            "run_id": 1,
            "in_dim": 2,
            "hidden_dim": 4,
            "out_dim": 2,
            "class_names": ["Root/A", "Root/B"],
        },
        centroids=_bundle()["centroids"],
    )
    loaded = sup.load_head(str(tmp_path))
    assert loaded is not None
    np.testing.assert_allclose(
        loaded["payload"]["centroids"], _bundle()["centroids"], atol=1e-6
    )


def _make_client(monkeypatch, tmp_path):
    created: list[str] = []
    real_mkstemp = tempfile.mkstemp

    def fake_mkstemp(*args, **kwargs):
        kwargs["dir"] = str(tmp_path)
        fd, path = real_mkstemp(*args, **kwargs)
        created.append(path)
        return fd, path

    monkeypatch.setattr(api_supervised.tempfile, "mkstemp", fake_mkstemp)
    bp = create_api_supervised_blueprint(
        analysis_deps=SimpleNamespace(),
        build_track_infos_fn=lambda _f, _r: [],
    )
    app = Flask(__name__)
    app.register_blueprint(bp)
    app.testing = True
    return app.test_client(), created


@pytest.mark.parametrize("route", ["/api/supervised/import", "/api/supervised/compare"])
def test_failed_upload_leaves_no_temp_file(monkeypatch, tmp_path, route):
    monkeypatch.setattr(
        api_supervised.pipeline, "export_supervised_head", lambda _deps: _bundle()
    )
    client, created = _make_client(monkeypatch, tmp_path)
    resp = client.post(
        route,
        data={"bundle": (io.BytesIO(b"not a torch file"), "head.pt")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    body = resp.get_json()
    assert body["ok"] is False and isinstance(body["error"], str)
    assert created, "upload should have created a temp file before failing"
    assert all(not os.path.exists(p) for p in created)
    assert not list(tmp_path.glob("*.pt"))


def test_successful_compare_deletes_temp_file_after_request(monkeypatch, tmp_path):
    monkeypatch.setattr(
        api_supervised.pipeline, "export_supervised_head", lambda _deps: _bundle()
    )
    bundle_path = str(tmp_path / "source.pt")
    # Write outside the temp upload dir to avoid confusing the glob scan.
    sup.write_head_bundle(bundle_path, _bundle())
    blob = open(bundle_path, "rb").read()
    os.unlink(bundle_path)

    client, created = _make_client(monkeypatch, tmp_path)
    resp = client.post(
        "/api/supervised/compare",
        data={"bundle": (io.BytesIO(blob), "head.pt")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    assert resp.get_json()["ok"] is True
    assert created
    assert all(not os.path.exists(p) for p in created)
