"""Tests for portable FeatureCache embedding bundles."""

import hashlib
import json
import struct
import zlib

import numpy as np
import pytest

from backend.embeddings.embedding_bundle import (
    BUNDLE_FORMAT,
    BUNDLE_FORMAT_VERSION,
    BUNDLE_MAGIC,
    BundleError,
    _HEADER_LEN,
    _BODY_LEN,
    current_source_versions,
    export_bundle,
    import_bundle,
    main,
    provenance_mismatches,
    read_bundle_header,
)
from backend.embeddings.feature_cache import FeatureCache
from backend.embeddings.mert_layers import MERT_LAYER_SOURCES

_DIMS = {
    "clap": 512,
    "clap_segments": 3 * 512,
    "clap_segment_pos": 3,
    "features": 6,
    "maest": 768,
    "maest_logits": 519,
    "maest_excerpts": 3 * 768,
    "maest_excerpts_logits": 3 * 519,
    "maest_layer7": 2304,
    "maest_excerpts_layer7": 3 * 2304,
    **{source: 1024 for source in MERT_LAYER_SOURCES},
    "mert_excerpts": 3 * len(MERT_LAYER_SOURCES) * 1024,
    "rhythm": 14,
    "structure": 6,
}


def _vec(rng, source):
    return rng.standard_normal(_DIMS[source]).astype(np.float32)


def _populate(fc, fps, *, seed=0):
    rng = np.random.default_rng(seed)
    versions = current_source_versions(fc)
    originals = {}
    for fp in fps:
        for source in (
            "clap", "clap_segments", "clap_segment_pos", "features",
            *MERT_LAYER_SOURCES, "mert_excerpts", "rhythm", "structure",
        ):
            vec = _vec(rng, source)
            fc.put(source, fp, vec, version=versions[source])
            originals[(source, fp)] = vec
        emb = _vec(rng, "maest")
        logits = _vec(rng, "maest_logits")
        excerpts = _vec(rng, "maest_excerpts")
        excerpt_logits = _vec(rng, "maest_excerpts_logits")
        layer7 = _vec(rng, "maest_layer7")
        excerpt_layer7 = _vec(rng, "maest_excerpts_layer7")
        fc.put_maest(
            fp, emb, logits, excerpts.reshape(3, 768), version=versions["maest"],
            layer7=layer7, layer7_version=versions["maest_layer7"],
            excerpt_logits=excerpt_logits.reshape(3, 519),
            excerpt_layer7=excerpt_layer7.reshape(3, 2304),
        )
        for source, vec in (
            ("maest", emb),
            ("maest_logits", logits),
            ("maest_excerpts", excerpts),
            ("maest_excerpts_logits", excerpt_logits),
            ("maest_layer7", layer7),
            ("maest_excerpts_layer7", excerpt_layer7),
        ):
            originals[(source, fp)] = vec
    fc.clear_memory()
    return originals


def _expected_stored(source, vec):
    if source in (
        "clap", "clap_segments", "maest_layer7", "maest_excerpts_layer7",
        "mert_excerpts", *MERT_LAYER_SOURCES,
    ):
        return vec.astype(np.float16).astype(np.float32)
    return vec


def _rewrite_header(path, mutate):
    """Rewrite a bundle's JSON header, keeping body bytes identical."""
    raw = path.read_bytes()
    assert raw.startswith(BUNDLE_MAGIC)
    pos = len(BUNDLE_MAGIC)
    hlen = _HEADER_LEN.unpack(raw[pos : pos + 4])[0]
    pos += 4
    header = json.loads(raw[pos : pos + hlen].decode("utf-8"))
    mutate(header)
    new_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    rest = raw[pos + hlen :]
    path.write_bytes(BUNDLE_MAGIC + _HEADER_LEN.pack(len(new_header)) + new_header + rest)


def _write_empty_bundle(path):
    body = b""
    header = {
        "format": BUNDLE_FORMAT,
        "format_version": BUNDLE_FORMAT_VERSION,
        "created_at": 0.0,
        "compression": "none",
        "row_count": 0,
        "fingerprint_count": 0,
        "body_size": 0,
        "body_sha256": hashlib.sha256(body).hexdigest(),
        "fingerprints_sha256": hashlib.sha256(b"").hexdigest(),
        "selection": {
            "fingerprints": "all",
            "sources": ["clap"],
            "current_versions_only": False,
        },
        "sources": [],
    }
    raw_header = json.dumps(header).encode("utf-8")
    path.write_bytes(
        BUNDLE_MAGIC
        + _HEADER_LEN.pack(len(raw_header))
        + raw_header
        + _BODY_LEN.pack(0)
    )


def test_roundtrip_all_default_sources_float16_and_float32(tmp_path):
    src = tmp_path / "src.db"
    fps = ["fp-a", "fp-b", "fp-c"]
    fc = FeatureCache(str(src))
    originals = _populate(fc, fps)
    bundle = tmp_path / "bundle.tsb"

    result = export_bundle(str(src), str(bundle), compress=True)
    header = result["header"]
    assert header["format"] == BUNDLE_FORMAT
    assert header["format_version"] == BUNDLE_FORMAT_VERSION
    assert header["row_count"] == 3 * len(_DIMS)
    assert header["fingerprint_count"] == 3
    assert header["compression"] == "zlib"
    names = {e["name"] for e in header["sources"]}
    assert "clap" in names and "clap_segments" in names
    assert "maest_layer7" in names
    assert set(MERT_LAYER_SOURCES) <= names
    assert "supervised" not in names  # excluded by default
    assert read_bundle_header(str(bundle))["body_sha256"] == header["body_sha256"]

    dest = tmp_path / "dest.db"
    imported = import_bundle(str(dest), str(bundle))
    assert imported["rows_imported"] == header["row_count"]
    assert imported["fingerprints"] == 3
    assert imported["forced"] is False

    dfc = FeatureCache(str(dest))
    versions = current_source_versions(dfc)
    for fp in fps:
        for source in _DIMS:
            vec = originals[(source, fp)]
            got = dfc.get(source, fp, version=versions[source])
            assert got is not None, (source, fp)
            assert got.dtype == np.float32
            expected = _expected_stored(source, vec)
            np.testing.assert_array_equal(got, expected)

    # presence/count/get_all serve the imported rows
    present = dfc.presence(versions, fps)
    for source in _DIMS:
        assert set(present[source]) == set(fps)
        assert dfc.count(source, versions[source]) == len(fps)
    all_clap = dfc.get_all("clap", fps, version=versions["clap"])
    assert set(all_clap) == set(fps)

    # float16 raw blobs are byte-identical after round-trip
    with fc._conn() as a, dfc._conn() as b:
        for fp in fps[:1]:
            for col in (
                "clap_embedding", "clap_segments", "maest_layer7",
                "maest_excerpts_layer7", "mert_excerpts", *MERT_LAYER_SOURCES,
            ):
                ra = a.execute(
                    f"SELECT {col} FROM audio_features WHERE fingerprint=?", (fp,)
                ).fetchone()[0]
                rb = b.execute(
                    f"SELECT {col} FROM audio_features WHERE fingerprint=?", (fp,)
                ).fetchone()[0]
                assert bytes(ra) == bytes(rb), col


def test_uncompressed_bundle_roundtrip_and_bbox(tmp_path):
    src = tmp_path / "src.db"
    fc = FeatureCache(str(src))
    rng = np.random.default_rng(2)
    versions = current_source_versions(fc)
    vec = rng.standard_normal(_DIMS["features"]).astype(np.float32)
    fc.put("features", "fp", vec, version=versions["features"])

    raw_bundle = tmp_path / "raw.tsb"
    comp_bundle = tmp_path / "comp.tsb"
    r1 = export_bundle(str(src), str(raw_bundle), sources=["features"], compress=False)
    r2 = export_bundle(str(src), str(comp_bundle), sources=["features"], compress=True)
    assert r1["header"]["compression"] == "none"
    assert r2["header"]["compression"] == "zlib"
    assert r1["payload_bytes"] == r1["body_bytes"]
    assert r2["body_bytes"] == r1["body_bytes"]

    dest = tmp_path / "dest.db"
    import_bundle(str(dest), str(raw_bundle))
    got = FeatureCache(str(dest)).get("features", "fp", version=versions["features"])
    np.testing.assert_array_equal(got, vec)


def test_fingerprint_selection_and_cli(tmp_path, capsys):
    src = tmp_path / "src.db"
    fc = FeatureCache(str(src))
    rng = np.random.default_rng(3)
    versions = current_source_versions(fc)
    for fp in ("fp-1", "fp-2", "fp-3"):
        fc.put("rhythm", fp, rng.standard_normal(14).astype(np.float32),
               version=versions["rhythm"])

    fps_file = tmp_path / "fps.txt"
    fps_file.write_text("# comment\nfp-1\n\nfp-3\n")
    bundle = tmp_path / "selected.tsb"
    rc = main([
        "export", str(src), str(bundle),
        "--fingerprints-file", str(fps_file),
        "--sources", "rhythm",
    ])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["rows"] == 2
    assert summary["fingerprints"] == 2
    header = read_bundle_header(str(bundle))
    assert header["selection"]["fingerprints"] == "explicit"
    assert header["fingerprint_count"] == 2

    dest = tmp_path / "dest.db"
    rc = main(["import", str(dest), str(bundle)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["rows_imported"] == 2
    dfc = FeatureCache(str(dest))
    assert dfc.has("rhythm", "fp-1", version=versions["rhythm"])
    assert dfc.has("rhythm", "fp-3", version=versions["rhythm"])
    assert not dfc.has("rhythm", "fp-2", version=versions["rhythm"])


def test_legacy_float32_rows_require_force_and_encode_to_current_spec(tmp_path):
    src = tmp_path / "legacy.db"
    fc = FeatureCache(str(src))
    versions = current_source_versions(fc)
    cur_clap = versions["clap"]
    legacy_version = cur_clap - 2  # e.g. v3 when current is v5
    legacy_vec = np.linspace(-1.0, 1.0, 64, dtype=np.float32)
    current_vec = np.linspace(2.0, 3.0, 64, dtype=np.float32)
    with fc._conn() as conn:
        conn.execute(
            "INSERT INTO audio_features (fingerprint, clap_embedding, version) "
            "VALUES (?, ?, ?)",
            ("legacy", legacy_vec.astype(np.float32).tobytes(), legacy_version),
        )
    fc.put("clap", "current", current_vec, version=cur_clap)

    all_bundle = tmp_path / "all.tsb"
    res = export_bundle(str(src), str(all_bundle), sources=["clap"])
    clap_entry = res["header"]["sources"][0]
    assert clap_entry["versions"] == {
        str(legacy_version): 1, str(cur_clap): 1
    }
    assert clap_entry["encodings"] == {"float16": 1, "float32": 1}
    assert clap_entry["current_version"] == cur_clap

    # current-only export skips the stale legacy row
    cur_only = tmp_path / "cur.tsb"
    res_cur = export_bundle(
        str(src), str(cur_only), sources=["clap"], current_versions_only=True
    )
    assert res_cur["header"]["row_count"] == 1
    assert res_cur["header"]["sources"][0]["versions"] == {str(cur_clap): 1}

    dest = tmp_path / "dest.db"
    with pytest.raises(BundleError, match="incompatible bundle provenance"):
        import_bundle(str(dest), str(all_bundle))
    assert not dest.exists()  # rejected before creating the target DB

    imported = import_bundle(str(dest), str(all_bundle), force=True)
    assert imported["forced"] is True
    assert imported["rows_imported"] == 2
    dfc = FeatureCache(str(dest))
    # The forced legacy row keeps its old version number but is written in the
    # current storage dtype, so it never mixes into the current-version space.
    assert not dfc.has("clap", "legacy", version=cur_clap)
    got_legacy = dfc.get("clap", "legacy", version=legacy_version)
    np.testing.assert_array_equal(
        got_legacy, legacy_vec.astype(np.float16).astype(np.float32)
    )
    got_current = dfc.get("clap", "current", version=cur_clap)
    np.testing.assert_array_equal(
        got_current, current_vec.astype(np.float16).astype(np.float32)
    )


def test_rejects_format_and_provenance_mismatches(tmp_path):
    src = tmp_path / "src.db"
    fc = FeatureCache(str(src))
    versions = current_source_versions(fc)
    fc.put("features", "fp", np.ones(6, np.float32), version=versions["features"])
    bundle = tmp_path / "b.tsb"
    export_bundle(str(src), str(bundle), sources=["features"], compress=False)
    original = bundle.read_bytes()

    # bad magic
    bad = tmp_path / "bad_magic.tsb"
    bad.write_bytes(b"NOTBUNDLE" + original[9:])
    with pytest.raises(BundleError, match="bad magic"):
        import_bundle(str(tmp_path / "d.db"), str(bad))

    # wrong format / newer format version
    for key, value, match in (
        ("format", "other-format", "not a trackspace embedding bundle"),
        ("format_version", BUNDLE_FORMAT_VERSION + 1, "unsupported bundle format"),
    ):
        p = tmp_path / f"bad_{key}.tsb"
        p.write_bytes(original)
        _rewrite_header(p, lambda h, k=key, v=value: h.__setitem__(k, v))
        with pytest.raises(BundleError, match=match):
            import_bundle(str(tmp_path / "d.db"), str(p), force=True)

    # provenance version mismatch rejected by default, force imports unchanged
    p = tmp_path / "mismatch.tsb"
    p.write_bytes(original)

    def bump(header):
        header["sources"][0]["current_version"] += 1

    _rewrite_header(p, bump)
    target = tmp_path / "mismatch_target.db"
    with pytest.raises(BundleError, match="incompatible bundle provenance"):
        import_bundle(str(target), str(p))
    assert not target.exists()
    res = import_bundle(str(target), str(p), force=True)
    assert res["rows_imported"] == 1

    # corrupted header JSON
    raw = original
    pos = len(BUNDLE_MAGIC)
    hlen = _HEADER_LEN.unpack(raw[pos : pos + 4])[0]
    bad_header = tmp_path / "bad_header.tsb"
    junk = b"{not json"
    bad_header.write_bytes(
        BUNDLE_MAGIC + _HEADER_LEN.pack(len(junk)) + junk + raw[pos + 4 + hlen :]
    )
    with pytest.raises(BundleError, match="not valid JSON"):
        read_bundle_header(str(bad_header))


def test_unknown_or_oversized_header_rejected(tmp_path):
    bundle = tmp_path / "empty.tsb"
    _write_empty_bundle(bundle)
    with pytest.raises(BundleError, match="empty"):
        import_bundle(str(tmp_path / "d.db"), str(bundle))

    bad = tmp_path / "huge.tsb"
    bad.write_bytes(BUNDLE_MAGIC + _HEADER_LEN.pack(10**9))
    with pytest.raises(BundleError, match="header length out of range"):
        read_bundle_header(str(bad))

    # tampered source name in header
    src = tmp_path / "src.db"
    fc = FeatureCache(str(src))
    versions = current_source_versions(fc)
    fc.put("features", "fp", np.ones(6, np.float32), version=versions["features"])
    good = tmp_path / "good.tsb"
    export_bundle(str(src), str(good), sources=["features"], compress=True)
    evil = tmp_path / "evil.tsb"
    evil.write_bytes(good.read_bytes())
    _rewrite_header(evil, lambda h: h["sources"][0].__setitem__("name", "evil"))
    with pytest.raises(BundleError, match="unknown source"):
        read_bundle_header(str(evil))


def test_corrupt_truncated_and_partial_bundles_write_nothing(tmp_path):
    src = tmp_path / "src.db"
    fc = FeatureCache(str(src))
    versions = current_source_versions(fc)
    fps = ["fp-1", "fp-2"]
    for fp in fps:
        fc.put("features", fp, np.ones(6, np.float32), version=versions["features"])
        fc.put("rhythm", fp, np.ones(14, np.float32), version=versions["rhythm"])
    bundle = tmp_path / "b.tsb"
    export_bundle(str(src), str(bundle), sources=["features", "rhythm"])
    data = bundle.read_bytes()

    # pre-existing sentinel row must survive every rejected import
    dest = tmp_path / "dest.db"
    dfc = FeatureCache(str(dest))
    dfc.put("features", "sentinel", np.zeros(6, np.float32),
            version=versions["features"])

    # corrupted body byte
    corrupt = tmp_path / "corrupt.tsb"
    mutated = bytearray(data)
    mutated[-5] ^= 0xFF
    corrupt.write_bytes(bytes(mutated))
    with pytest.raises(
        BundleError,
        match="corrupt compressed bundle body|checksum|exceeds declared size|mismatch",
    ):
        import_bundle(str(dest), str(corrupt))
    assert dfc.get("features", "fp-1", version=versions["features"]) is None
    assert dfc.has("features", "sentinel", version=versions["features"])

    # truncated bundle file
    truncated = tmp_path / "truncated.tsb"
    truncated.write_bytes(data[:-3])
    with pytest.raises(BundleError, match="body length does not match file size"):
        import_bundle(str(dest), str(truncated))

    # header claims extra row -> body validation fails before writes
    partial = tmp_path / "partial.tsb"
    partial.write_bytes(data)

    def more_rows(header):
        header["row_count"] += 1
        header["fingerprint_count"] += 1
        header["sources"][0]["rows"] += 1

    _rewrite_header(partial, more_rows)
    with pytest.raises(BundleError):
        import_bundle(str(dest), str(partial))
    assert dfc.get("features", "fp-1", version=versions["features"]) is None
    assert dfc.count("features") == 1  # only the sentinel remains


def test_rejects_bad_record_blob_length_and_encoding(tmp_path):
    src = tmp_path / "src.db"
    fc = FeatureCache(str(src))
    versions = current_source_versions(fc)
    fc.put("features", "fp", np.ones(6, np.float32), version=versions["features"])
    bundle = tmp_path / "b.tsb"
    export_bundle(str(src), str(bundle), sources=["features"], compress=False)
    raw = bytearray(bundle.read_bytes())
    pos = len(BUNDLE_MAGIC)
    hlen = _HEADER_LEN.unpack(raw[pos : pos + 4])[0]
    record_off = pos + 4 + hlen + 8
    # blob_len is the last 4 bytes of the record header
    struct.pack_into(">I", raw, record_off + 12, 0xFFFFFFFF)
    bad = tmp_path / "huge_blob.tsb"
    bad.write_bytes(bytes(raw))
    with pytest.raises(BundleError, match="blob length out of range"):
        import_bundle(str(tmp_path / "d.db"), str(bad))

    # bad encoding code
    raw2 = bytearray(bundle.read_bytes())
    struct.pack_into(">B", raw2, record_off + 11, 9)
    bad2 = tmp_path / "bad_enc.tsb"
    bad2.write_bytes(bytes(raw2))
    with pytest.raises(BundleError, match="unknown encoding"):
        import_bundle(str(tmp_path / "d.db"), str(bad2))


def test_imported_rows_serve_composite_gather_and_small_projection(tmp_path):
    from backend.embeddings.layout import (
        _gather_composite_vecs, _source_row_cache_clear, compute_projection,
    )
    from backend.embeddings.projection_backends import reset_projection_backend_cache
    from backend.embeddings.layout import _revision_layout_cache, _composite_cache

    src = tmp_path / "src.db"
    fps = [f"fp-{i}" for i in range(4)]
    fc = FeatureCache(str(src))
    _populate(fc, fps, seed=5)
    bundle = tmp_path / "b.tsb"
    export_bundle(str(src), str(bundle))
    dest = tmp_path / "dest.db"
    import_bundle(str(dest), str(bundle))
    dfc = FeatureCache(str(dest))

    infos = [{"path": f"Root/Genre/track{i}.mp3", "fingerprint": fp}
             for i, fp in enumerate(fps)]
    paths, matrix, *_rest = _gather_composite_vecs(
        infos, dfc, sources=("maest", "rhythm"), required_sources=("maest",),
    )
    assert len(paths) == 4
    assert matrix.shape[0] == 4
    assert matrix.shape[1] == _DIMS["maest"] + _DIMS["rhythm"]
    assert np.isfinite(matrix).all()

    # Clear in-process layout caches so the small PCA projection actually reads
    # the imported rows through the FeatureCache.
    _composite_cache.clear()
    _source_row_cache_clear()
    _revision_layout_cache.clear()
    reset_projection_backend_cache()
    projected = compute_projection(
        infos,
        dfc,
        method="pca",
        sources=("maest",),
        required_sources=("maest",),
        dims=2,
    )
    assert len(projected) == 4
    assert {p["path"] for p in projected} == {i["path"] for i in infos}
    assert all(np.isfinite([p["x"], p["y"]]).all() for p in projected)
