"""Unit tests for the source-parameterised FeatureCache."""

import json

import numpy as np
import pytest

from backend.embeddings import feature_cache as feature_cache_module
from backend.embeddings.feature_cache import (
    _LAYOUT_PATHS_ZLIB_PREFIX,
    _SOURCES,
    _TSNE_FIT_KEEP,
    _TSNE_FIT_MAGIC,
    _TSNE_FIT_MAGIC_ZLIB,
    FeatureCache,
)
from backend.embeddings.mert_layers import MERT_LAYER_SOURCES
from tests.conftest import install_counting_conn


def _mk(tmp_path, max_memory: int = 2000) -> FeatureCache:
    return FeatureCache(str(tmp_path / "features.db"), max_memory=max_memory)


def test_reopening_prunes_old_fanout_journal_batches(tmp_path):
    path = str(tmp_path / "features.db")
    fc = FeatureCache(path, max_memory=2000)
    for batch_id in range(1, 26):
        fc.journal_add(batch_id, f"/a/{batch_id}.mp3", f"/b/{batch_id}.mp3")

    # Reopening runs startup pruning: keep only the newest batches.
    fc2 = FeatureCache(path, max_memory=2000)
    with fc2._conn() as conn:
        batches = [
            int(r[0])
            for r in conn.execute(
                "SELECT DISTINCT batch_id FROM fanout_journal ORDER BY batch_id"
            ).fetchall()
        ]
    assert batches == list(range(6, 26))
    assert fc2.latest_move_batch() is not None


def test_reopening_prunes_stale_fanout_journal_rows(tmp_path):
    path = str(tmp_path / "features.db")
    fc = FeatureCache(path, max_memory=2000)
    fc.journal_add(1, "/old/a.mp3", "/old/b.mp3")
    with fc._conn() as conn:
        conn.execute(
            "UPDATE fanout_journal SET created_at = created_at - 40 * 86400"
        )

    fc2 = FeatureCache(path, max_memory=2000)
    with fc2._conn() as conn:
        count = conn.execute("SELECT COUNT(*) FROM fanout_journal").fetchone()[0]
    assert count == 0


def test_roundtrip_each_source(tmp_path):
    fc = _mk(tmp_path)
    for i, source in enumerate(_SOURCES):
        fp = f"fp-{i}"
        vec = (np.arange(4 + i, dtype=np.float32) + 1.0)

        assert fc.get(source, fp) is None
        assert fc.has(source, fp) is False

        fc.put(source, fp, vec)

        assert fc.has(source, fp) is True
        got = fc.get(source, fp)
        assert got is not None
        np.testing.assert_allclose(got, vec)
        assert fc.count(source) == 1

        # The memory LRU is version-blind (as in the original cache); SQL reads
        # apply the version filter.
        fc.clear_memory()
        assert fc.get(source, fp, version=999) is None
        assert fc.has(source, fp, version=999) is False


def test_get_all_ignores_version_in_mem_and_filters_in_sql(tmp_path):
    fc = _mk(tmp_path)
    fc.put("clap", "a", np.ones(4, np.float32))
    fc.put("clap", "b", np.ones(4, np.float32), version=2)

    assert set(fc.get_all("clap", ["a", "b", "missing"])) == {"a", "b"}
    fc.clear_memory()
    assert set(fc.get_all("clap", ["a", "b"], version=0)) == {"a"}
    fc.clear_memory()
    assert set(fc.get_all("clap", ["a", "b"], version=2)) == {"b"}


def test_source_fingerprints_is_sorted_and_version_filtered(tmp_path):
    fc = _mk(tmp_path)
    fc.put("clap", "z", np.ones(4, np.float32))
    fc.put("clap", "a", np.ones(4, np.float32))
    fc.put("clap", "old", np.ones(4, np.float32), version=2)
    fc.put("maest", "m", np.ones(4, np.float32))

    assert fc.source_fingerprints("clap") == ["a", "z"]
    assert fc.source_fingerprints("clap", version=2) == ["old"]
    assert fc.source_fingerprints("clap", version=999) == []
    assert fc.source_fingerprints("maest") == ["m"]


def test_float16_sources_halve_blob_and_decode_to_float32(tmp_path):
    fc = _mk(tmp_path)
    rng = np.random.default_rng(0)
    vec = rng.standard_normal(64).astype(np.float32)
    for source in (
        "clap", "clap_segments", "maest_layer7", "maest_excerpts_layer7",
        "mert_excerpts", *MERT_LAYER_SOURCES
    ):
        fc.put(source, "fp", vec, version=1)
        fc.clear_memory()
        col = _SOURCES[source].blob_col
        with fc._conn() as conn:
            row = conn.execute(
                f"SELECT {col} FROM audio_features WHERE fingerprint='fp'"
            ).fetchone()
        assert len(row[0]) == vec.size * 2
        got = fc.get(source, "fp", version=1)
        assert got.dtype == np.float32
        assert got.shape == vec.shape
        expected = vec.astype(np.float16).astype(np.float32)
        np.testing.assert_array_equal(got, expected)
    # Shared-MAEST sources keep the exact float32 encoding.
    for source in ("maest_excerpts", "maest_excerpts_logits"):
        fc.put(source, "fp2", vec, version=1)
        fc.clear_memory()
        got = fc.get(source, "fp2", version=1)
        np.testing.assert_array_equal(got, vec)


def test_put_maest_writes_and_preserves_per_excerpt_outputs(tmp_path):
    fc = _mk(tmp_path)
    emb = np.ones(8, np.float32)
    logits = np.ones(519, np.float32)
    exc = np.arange(3 * 768, dtype=np.float32).reshape(3, 768)
    exc_logits = np.arange(3 * 519, dtype=np.float32).reshape(3, 519)
    exc_l7 = np.arange(3 * 2304, dtype=np.float32).reshape(3, 2304)
    fc.put_maest(
        "fp", emb, logits, excerpts=exc, version=2,
        excerpt_logits=exc_logits, excerpt_layer7=exc_l7, layer7_version=2,
    )
    fc.clear_memory()
    np.testing.assert_allclose(
        fc.get("maest_excerpts", "fp", version=2), exc.reshape(-1)
    )
    np.testing.assert_allclose(
        fc.get("maest_excerpts_logits", "fp", version=2),
        exc_logits.reshape(-1),
    )
    got_l7 = fc.get("maest_excerpts_layer7", "fp", version=2)
    np.testing.assert_array_equal(
        got_l7, exc_l7.astype(np.float16).astype(np.float32).reshape(-1)
    )
    # A pooled-only write leaves the per-excerpt blobs untouched.
    fc.put_maest("fp", emb, logits, version=2)
    assert fc.has("maest_excerpts", "fp", version=2)
    assert fc.has("maest_excerpts_logits", "fp", version=2)
    assert fc.has("maest_excerpts_layer7", "fp", version=2)


def test_put_maest_writes_layer7_atomically(tmp_path):
    fc = _mk(tmp_path)
    emb = np.arange(8, dtype=np.float32)
    logits = np.arange(519, dtype=np.float32)
    layer7 = np.arange(2304, dtype=np.float32)
    # One call writes the pooled pair AND the layer-7 vector in the same row,
    # each under its own version column (layer-7 defaults to the maest version).
    fc.put_maest("fp", emb, logits, version=3, layer7=layer7)
    assert fc.has("maest", "fp", version=3)
    assert fc.has("maest_layer7", "fp", version=3)
    got = fc.get("maest_layer7", "fp", version=3)
    assert got is not None and got.shape == (2304,)
    np.testing.assert_allclose(got, layer7)
    assert fc.count("maest_layer7") == 1
    # A distinct layer-7 version is honoured (SQL reads filter by version; the
    # memory LRU is version-blind, so drop it to exercise the SQL path).
    fc.put_maest(
        "fp2", emb, logits, version=3, layer7=layer7, layer7_version=7
    )
    assert fc.has("maest_layer7", "fp2", version=7)
    fc.clear_memory()
    assert fc.has("maest_layer7", "fp2", version=3) is False
    assert fc.has("maest_layer7", "fp2", version=7)


def test_put_maest_without_layer7_preserves_existing(tmp_path):
    fc = _mk(tmp_path)
    layer7 = np.arange(2304, dtype=np.float32)
    fc.put_maest(
        "fp", np.ones(8, np.float32), np.ones(519, np.float32),
        version=1, layer7=layer7,
    )
    # A caller with only the pooled pair must not erase a stored layer-7 vector.
    fc.put_maest(
        "fp", np.full(8, 2.0, np.float32), np.ones(519, np.float32), version=1
    )
    assert fc.has("maest_layer7", "fp", version=1)
    np.testing.assert_allclose(fc.get("maest_layer7", "fp", version=1), layer7)


def test_mert_l19_roundtrip(tmp_path):
    fc = _mk(tmp_path)
    vec = np.arange(1024, dtype=np.float32)
    fc.put("mert_l19", "fp", vec, version=2)
    assert fc.has("mert_l19", "fp", version=2)
    np.testing.assert_allclose(fc.get("mert_l19", "fp", version=2), vec)
    fc.clear_memory()
    assert fc.has("mert_l19", "fp", version=3) is False


def test_mert_probe_layers_share_version_and_purge_together(tmp_path):
    fc = _mk(tmp_path)
    for i, source in enumerate(MERT_LAYER_SOURCES):
        fc.put(source, "fp", np.full(1024, float(i + 1), np.float32), version=1)
    assert all(fc.has(source, "fp", version=1) for source in MERT_LAYER_SOURCES)
    assert all(fc.count(source, 1) == 1 for source in MERT_LAYER_SOURCES)
    fc.clear_memory()
    assert all(not fc.has(source, "fp", version=2) for source in MERT_LAYER_SOURCES)
    # Startup purge iterates every versioned source; shared-version columns all
    # read as absent once the version bumps.
    for source in MERT_LAYER_SOURCES:
        fc.purge_old_versions(source, 2)
    fc.clear_memory()
    assert all(not fc.has(source, "fp", version=1) for source in MERT_LAYER_SOURCES)
    assert all(fc.count(source) == 0 for source in MERT_LAYER_SOURCES)


_FAMILY = (
    "maest", "maest_logits", "maest_excerpts", "maest_excerpts_logits",
    "maest_layer7", "maest_excerpts_layer7",
)


def test_reconcile_source_fingerprint_atomic_purge(tmp_path):
    """A family reconcile blanks all family blobs AND records the fingerprint."""
    fc = _mk(tmp_path)
    fc.put_maest(
        "m", np.ones(8, np.float32), np.ones(519, np.float32),
        version=3, layer7=np.ones(2304, np.float32),
        excerpts=np.ones((1, 768), np.float32),
        excerpt_logits=np.ones((1, 519), np.float32),
        excerpt_layer7=np.ones((1, 2304), np.float32),
    )
    fc.put("clap", "c", np.ones(4, np.float32), version=9)
    e0 = fc.write_epoch()

    assert fc.reconcile_source_fingerprint("maest_checkpoint_sha256", "sha-AAA", _FAMILY) is True
    assert fc.get_meta("maest_checkpoint_sha256") == "sha-AAA"
    assert fc.has("maest", "m", version=3) is False
    assert fc.has("maest_layer7", "m", version=3) is False
    assert fc.has("maest_logits", "m", version=3) is False
    assert fc.has("maest_excerpts", "m", version=3) is False
    assert fc.has("maest_excerpts_logits", "m", version=3) is False
    assert fc.has("maest_excerpts_layer7", "m", version=3) is False
    # Unrelated block preserved; LRU evicted; epoch bumped (invalidates presence).
    assert fc.has("clap", "c", version=9) is True
    assert not any(
        k.startswith((
            "maest:", "maestlog:", "maestexc:", "maestexclog:", "maestl7:",
            "maestexcl7:",
        ))
        for k in fc._mem
    )
    assert fc.write_epoch() > e0

    # Already matching -> no-op (no purge, no epoch bump).
    e1 = fc.write_epoch()
    assert fc.reconcile_source_fingerprint("maest_checkpoint_sha256", "sha-AAA", _FAMILY) is False
    assert fc.write_epoch() == e1


def test_reconcile_source_fingerprint_rolls_back_on_failure(tmp_path, monkeypatch):
    """A failed reconcile leaves old rows AND the old fingerprint, epoch intact."""
    import sqlite3

    from backend.sqlite_conn import ClosingConnection

    fc = _mk(tmp_path)
    fc.put_maest("m", np.ones(8, np.float32), np.ones(519, np.float32), version=3)
    fc.set_meta("maest_checkpoint_sha256", "old")
    e0 = fc.write_epoch()

    class _FailOnUpdate(sqlite3.Connection):
        def execute(self, sql, params=()):
            if sql.strip().startswith("UPDATE"):
                raise sqlite3.OperationalError("injected reconcile failure")
            return super().execute(sql, params)

    def _failing_conn():
        conn = sqlite3.connect(fc._db_path, factory=_FailOnUpdate)
        conn.execute("PRAGMA busy_timeout=30000")
        return ClosingConnection(conn)

    monkeypatch.setattr(fc, "_conn", _failing_conn)
    assert fc.reconcile_source_fingerprint("maest_checkpoint_sha256", "new", _FAMILY) is False
    # No fingerprint recorded and no rows blanked: the transaction rolled back.
    assert fc.get_meta("maest_checkpoint_sha256") == "old"
    assert fc.has("maest", "m", version=3) is True
    assert fc.write_epoch() == e0


def test_layer7_absent_on_old_row_while_other_sources_survive(tmp_path):
    """A pre-layer7 row (migration version absent) reads absent, unrelated kept."""
    fc = _mk(tmp_path)
    # Write a maest row without layer-7 (the pre-this-slice shape).
    fc.put_maest("fp", np.ones(8, np.float32), np.ones(519, np.float32), version=1)
    fc.put("clap", "fp", np.ones(4, np.float32), version=1)
    # layer-7 is absent (empty blob reads as a miss) while clap is untouched.
    assert fc.has("maest", "fp", version=1)
    assert fc.has("maest_layer7", "fp", version=1) is False
    assert fc.has("clap", "fp", version=1)
    np.testing.assert_allclose(fc.get("clap", "fp", version=1), np.ones(4, np.float32))


def test_migration_old_schema_adds_new_columns_preserving_data(tmp_path):
    """A DB created before the genre_full columns migrates via ALTER, data intact."""
    import sqlite3

    db = tmp_path / "old.db"
    # Simulate the pre-genre-full schema: no maest_layer7 / mert_l19 columns.
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE audio_features ("
            " fingerprint TEXT PRIMARY KEY,"
            " clap_embedding BLOB NOT NULL,"
            " version INTEGER NOT NULL DEFAULT 0,"
            " maest_embedding BLOB, maest_logits BLOB, maest_excerpts BLOB,"
            " maest_version INTEGER NOT NULL DEFAULT 0,"
            " rhythm BLOB, rhythm_version INTEGER NOT NULL DEFAULT 0)"
        )
        conn.execute(
            "CREATE TABLE feature_meta (key TEXT PRIMARY KEY, value TEXT)"
        )
        conn.execute(
            "CREATE TABLE fanout_journal (id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " batch_id INTEGER NOT NULL, source TEXT NOT NULL, target TEXT NOT NULL,"
            " created_at REAL NOT NULL, undone INTEGER NOT NULL DEFAULT 0)"
        )
        conn.execute(
            "CREATE TABLE origin_folders (fingerprint TEXT PRIMARY KEY,"
            " origin TEXT NOT NULL, recorded_at REAL NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE layout_cache (revision TEXT PRIMARY KEY,"
            " paths TEXT NOT NULL, xy BLOB NOT NULL, created_at REAL NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE tsne_fit_cache (config_key TEXT PRIMARY KEY,"
            " blob BLOB NOT NULL, created_at REAL NOT NULL)"
        )

    fc = FeatureCache(str(db))  # __init__ runs the ALTER migration
    # Old data is preserved, and the new columns exist and are writable.
    with fc._conn() as conn:
        conn.execute(
            "INSERT INTO audio_features (fingerprint, clap_embedding, maest_embedding,"
            " maest_version, rhythm, rhythm_version) VALUES (?, ?, ?, ?, ?, ?)",
            ("old", b"", b"\x01" * 8, 1, b"\x02" * 3, 1),
        )
    assert fc.has("maest", "old", version=1)
    assert fc.has("rhythm", "old", version=1)
    assert fc.has("maest_layer7", "old", version=1) is False
    # Writing the new sources works after migration.
    fc.put("mert_l19", "old", np.ones(1024, np.float32), version=1)
    fc.put_maest(
        "old", np.ones(8, np.float32), np.ones(519, np.float32),
        version=1, layer7=np.ones(2304, np.float32),
    )
    assert fc.has("maest_layer7", "old", version=1)
    assert fc.has("mert_l19", "old", version=1)


def test_put_maest_writes_pair_and_count(tmp_path):
    fc = _mk(tmp_path)
    emb = np.arange(8, dtype=np.float32)
    logits = np.arange(519, dtype=np.float32)
    fc.put_maest("fp", emb, logits, version=1)

    assert fc.has("maest", "fp", version=1)
    assert fc.has("maest_logits", "fp", version=1)
    got_emb = fc.get("maest", "fp", version=1)
    got_logits = fc.get("maest_logits", "fp", version=1)
    assert got_emb is not None and got_logits is not None
    np.testing.assert_allclose(got_emb, emb)
    np.testing.assert_allclose(got_logits, logits)
    assert fc.count("maest") == 1


def test_lru_eviction_across_mixed_prefixes(tmp_path):
    fc = _mk(tmp_path, max_memory=3)
    fc.put("clap", "a", np.ones(2, np.float32))
    fc.put("features", "b", np.ones(2, np.float32))
    fc.put("rhythm", "c", np.ones(2, np.float32))
    assert set(fc._mem) == {"clap:a", "feat:b", "rhythm:c"}

    fc.put("maest", "d", np.ones(2, np.float32))
    assert "clap:a" not in fc._mem
    assert len(fc._mem) == 3
    # Evicted from memory but still readable from SQLite.
    assert fc.get("clap", "a") is not None


def test_purge_old_versions_evicts_clap_mem(tmp_path):
    fc = _mk(tmp_path)
    fc.put("clap", "fp", np.ones(4, np.float32), version=2)
    assert "clap:fp" in fc._mem

    assert fc.purge_old_versions("clap", 3) == 1
    assert "clap:fp" not in fc._mem
    assert fc.get("clap", "fp", version=2) is None


def test_purge_old_versions_nulls_maest_pair(tmp_path):
    fc = _mk(tmp_path)
    fc.put_maest("fp", np.ones(4, np.float32), np.ones(519, np.float32), version=2)
    assert fc.has("maest", "fp", version=2)
    assert fc.has("maest_logits", "fp", version=2)

    assert fc.purge_old_versions("maest", 3) == 1
    assert fc.get("maest", "fp", version=2) is None
    assert fc.get("maest_logits", "fp", version=2) is None
    assert not any(k.startswith(("maest:", "maestlog:")) for k in fc._mem)


def test_get_all_chunks_large_batches(tmp_path):
    fc = _mk(tmp_path)
    fps = [f"fp{i}" for i in range(550)]
    for fp in fps:
        fc.put("rhythm", fp, np.ones(3, np.float32))
    fc.clear_memory()

    got = fc.get_all("rhythm", fps)
    assert len(got) == 550


def test_write_epoch_bumps_on_write_and_purge(tmp_path):
    fc = _mk(tmp_path)
    e0 = fc.write_epoch()
    fc.put("clap", "fp", np.ones(2, np.float32))
    e1 = fc.write_epoch()
    assert e1 > e0
    assert fc.purge_old_versions("clap", 1) == 1
    assert fc.write_epoch() > e1


def test_unknown_source_raises(tmp_path):
    fc = _mk(tmp_path)
    with pytest.raises(ValueError):
        fc.get("nope", "fp")
    with pytest.raises(ValueError):
        fc.put("nope", "fp", np.ones(2, np.float32))


# ── Prefixed-key LRU behaviour ────────────────────────────────


def test_lru_keys_use_documented_source_prefixes(tmp_path):
    """Every source maps to its own prefix, so mixed-source keys cannot collide."""
    fc = _mk(tmp_path, max_memory=len(_SOURCES) + 4)
    for i, source in enumerate(_SOURCES):
        fc.put(source, f"fp{i}", np.ones(2, np.float32))

    expected = {f"{_SOURCES[s].lru_prefix}fp{i}" for i, s in enumerate(_SOURCES)}
    assert set(fc._mem) == expected


def test_lru_get_promotes_recency(tmp_path):
    fc = _mk(tmp_path, max_memory=2)
    fc.put("clap", "a", np.ones(2, np.float32))
    fc.put("features", "b", np.ones(2, np.float32))

    # Touching the oldest key makes it the most recently used.
    assert fc.get("clap", "a") is not None
    fc.put("rhythm", "c", np.ones(2, np.float32))

    assert "feat:b" not in fc._mem  # evicted: it was the least recently used
    assert set(fc._mem) == {"clap:a", "rhythm:c"}


def test_lru_get_all_promotes_recency(tmp_path):
    fc = _mk(tmp_path, max_memory=2)
    fc.put("clap", "a", np.ones(2, np.float32))
    fc.put("clap", "b", np.ones(2, np.float32))

    # get_all promotes the keys it returns, so "a" survives and "b" is next out.
    fc.get_all("clap", ["a"])
    fc.put("rhythm", "c", np.ones(2, np.float32))

    assert "clap:b" not in fc._mem
    assert set(fc._mem) == {"clap:a", "rhythm:c"}


def test_purge_maest_evicts_only_maest_prefixes(tmp_path):
    fc = _mk(tmp_path, max_memory=16)
    fc.put("clap", "c", np.ones(2, np.float32))
    fc.put("features", "e", np.ones(2, np.float32))
    fc.put("rhythm", "r", np.ones(2, np.float32))
    fc.put_maest("m", np.ones(4, np.float32), np.ones(8, np.float32), version=1)
    assert {"maest:m", "maestlog:m"} <= set(fc._mem)

    assert fc.purge_old_versions("maest", 2) == 1
    assert not any(k.startswith(("maest:", "maestlog:")) for k in fc._mem)
    assert {"clap:c", "feat:e", "rhythm:r"} <= set(fc._mem)


def test_put_maest_writes_excerpts(tmp_path):
    fc = _mk(tmp_path)
    excerpts = np.arange(3 * 8, dtype=np.float32).reshape(3, 8)
    fc.put_maest(
        "fp", np.ones(8, np.float32), np.ones(519, np.float32),
        excerpts=excerpts, version=1,
    )
    assert fc.has("maest_excerpts", "fp", version=1)
    got = fc.get("maest_excerpts", "fp", version=1)
    assert got is not None
    np.testing.assert_allclose(got, excerpts.reshape(-1))


def test_put_maest_without_excerpts_preserves_existing(tmp_path):
    fc = _mk(tmp_path)
    excerpts = np.ones((2, 4), np.float32)
    fc.put_maest(
        "fp", np.ones(8, np.float32), np.ones(519, np.float32),
        excerpts=excerpts, version=1,
    )
    # A caller with only the pooled pair must not erase mined vectors.
    fc.put_maest("fp", np.full(8, 2.0, np.float32), np.ones(519, np.float32), version=1)
    assert fc.has("maest_excerpts", "fp", version=1)


def test_purge_maest_clears_excerpts(tmp_path):
    fc = _mk(tmp_path)
    fc.put_maest(
        "fp", np.ones(4, np.float32), np.ones(8, np.float32),
        excerpts=np.ones((2, 4), np.float32), version=1,
    )
    assert fc.purge_old_versions("maest", 2) == 1
    assert fc.get("maest_excerpts", "fp", version=1) is None
    assert not any(k.startswith("maestexc:") for k in fc._mem)


def test_supervised_source_roundtrip_and_versioning(tmp_path):
    fc = _mk(tmp_path)
    v1 = np.ones(4, np.float32)
    v2 = np.full(4, 2.0, np.float32)
    fc.put("supervised", "fp", v1, version=1)
    fc.clear_memory()
    assert fc.has("supervised", "fp", version=1)
    assert fc.has("supervised", "fp", version=2) is False

    # A retrain rewrites the same row under the new run id.
    fc.put("supervised", "fp", v2, version=2)
    fc.clear_memory()
    assert fc.get("supervised", "fp", version=1) is None
    np.testing.assert_allclose(fc.get("supervised", "fp", version=2), v2)


def test_meta_roundtrip_and_missing(tmp_path):
    fc = _mk(tmp_path)
    assert fc.get_meta("supervised_run_id") is None
    fc.set_meta("supervised_run_id", 3)
    assert fc.get_meta("supervised_run_id") == "3"
    fc.set_meta("supervised_run_id", 4)
    assert fc.get_meta("supervised_run_id") == "4"


# ── Byte budget (max_memory_bytes) ────────────────────────────


def _mk_bytes(tmp_path, budget: int, max_memory: int = 1_000_000) -> FeatureCache:
    return FeatureCache(
        str(tmp_path / "features.db"),
        max_memory=max_memory,
        max_memory_bytes=budget,
    )


def test_memory_bytes_tracks_puts_and_overwrites(tmp_path):
    fc = _mk(tmp_path)
    assert fc.memory_bytes() == 0

    vec = np.ones(10, np.float32)
    fc.put("clap", "a", vec)
    assert fc.memory_bytes() == int(vec.nbytes)

    # Overwrite: the old array's bytes are subtracted before the new counted.
    bigger = np.ones(20, np.float32)
    fc.put("clap", "a", bigger)
    assert fc.memory_bytes() == int(bigger.nbytes)

    smaller = np.ones(4, np.float32)
    fc.put("clap", "a", smaller)
    assert fc.memory_bytes() == int(smaller.nbytes)


def test_byte_budget_evicts_lru_entries(tmp_path):
    fc = _mk_bytes(tmp_path, budget=64)
    fc.put("clap", "a", np.ones(8, np.float32))  # 32 B
    fc.put("clap", "b", np.ones(8, np.float32))  # 64 B total — at budget
    assert set(fc._mem) == {"clap:a", "clap:b"}

    fc.put("clap", "c", np.ones(8, np.float32))  # 96 B > 64 → evict oldest
    assert "clap:a" not in fc._mem
    assert set(fc._mem) == {"clap:b", "clap:c"}
    assert fc.memory_bytes() == 64


def test_entry_cap_still_applies_with_byte_budget(tmp_path):
    # Entry cap and byte budget are independent limits; either may trigger.
    fc = FeatureCache(
        str(tmp_path / "features.db"),
        max_memory=2,
        max_memory_bytes=1_000_000,
    )
    for i in range(3):
        fc.put("clap", str(i), np.ones(8, np.float32))
    assert len(fc._mem) == 2
    assert "clap:0" not in fc._mem


def test_no_byte_eviction_when_budget_none(tmp_path):
    fc = _mk(tmp_path, max_memory=2)
    fc.put("clap", "a", np.ones(1024, np.float32))
    fc.put("clap", "b", np.ones(1024, np.float32))
    # 8 KiB across two entries; the entry cap (not bytes) governs eviction.
    assert set(fc._mem) == {"clap:a", "clap:b"}
    assert fc.memory_bytes() == 2 * int(np.ones(1024, np.float32).nbytes)
    fc.put("clap", "c", np.ones(1024, np.float32))
    assert "clap:a" not in fc._mem


def test_prefix_eviction_subtracts_bytes(tmp_path):
    fc = _mk(tmp_path)
    emb = np.ones(8, np.float32)
    logits = np.ones(519, np.float32)
    clap = np.ones(4, np.float32)
    fc.put_maest("m", emb, logits, version=1)
    fc.put("clap", "c", clap)
    assert fc.memory_bytes() == emb.nbytes + logits.nbytes + clap.nbytes

    with fc._lock:
        fc._evict_mem_keys_with_prefix_unlocked("maest:")
    assert fc.memory_bytes() == logits.nbytes + clap.nbytes
    with fc._lock:
        fc._evict_mem_keys_with_prefix_unlocked("maestlog:")
    assert fc.memory_bytes() == clap.nbytes
    assert set(fc._mem) == {"clap:c"}


def test_purge_old_versions_subtracts_bytes(tmp_path):
    fc = _mk(tmp_path)
    emb = np.ones(8, np.float32)
    logits = np.ones(519, np.float32)
    clap = np.ones(4, np.float32)
    fc.put_maest("m", emb, logits, version=1)
    fc.put("clap", "c", clap)

    assert fc.purge_old_versions("maest", 2) == 1
    assert fc.memory_bytes() == clap.nbytes
    assert set(fc._mem) == {"clap:c"}


def test_get_all_refreshes_recency_under_byte_eviction(tmp_path):
    fc = _mk_bytes(tmp_path, budget=96)
    fc.put("clap", "a", np.ones(8, np.float32))  # 32 B
    fc.put("clap", "b", np.ones(8, np.float32))  # 64 B
    # Touching "a" makes "b" the least recently used.
    fc.get_all("clap", ["a"])
    fc.put("clap", "c", np.ones(8, np.float32))  # 96 B — at budget
    assert set(fc._mem) == {"clap:a", "clap:b", "clap:c"}
    fc.put("clap", "d", np.ones(8, np.float32))  # 128 B > 96 → evict "b"
    assert "clap:b" not in fc._mem
    assert set(fc._mem) == {"clap:a", "clap:c", "clap:d"}


def test_oversized_entry_survives_own_put_but_is_lru_evictable(tmp_path):
    fc = _mk_bytes(tmp_path, budget=16)
    big = np.ones(1024, np.float32)  # 4 KiB ≫ budget
    fc.put("clap", "a", big)
    assert set(fc._mem) == {"clap:a"}
    assert fc.memory_bytes() == int(big.nbytes)

    # A later put evicts it like any other LRU entry; the guard only stops its
    # own put from looping the cache empty.
    fc.put("clap", "b", np.ones(2, np.float32))
    assert set(fc._mem) == {"clap:b"}
    assert fc.memory_bytes() == 8


# ── presence() memo ───────────────────────────────────────────


def test_presence_memo_hit_avoids_second_sql(tmp_path):
    fc = _mk(tmp_path)
    for src in ("clap", "maest"):
        fc.put(src, "a", np.ones(4, np.float32), version=1)
    fc.clear_memory()  # force the SQL path
    counter = [0]
    install_counting_conn(fc, counter)

    versions = {"clap": 1, "maest": 1}
    first = fc.presence(versions, ["a"])
    assert first["clap"] == {"a": True}
    assert first["maest"] == {"a": True}
    n = counter[0]
    assert n > 0

    assert fc.presence(versions, ["a"]) == first
    assert counter[0] == n  # memo hit: no second scan


def test_presence_memo_put_and_purge_invalidate(tmp_path):
    fc = _mk(tmp_path)
    fc.put("clap", "a", np.ones(4, np.float32), version=1)
    fc.clear_memory()
    counter = [0]
    install_counting_conn(fc, counter)

    versions = {"clap": 1}
    assert fc.presence(versions, ["a"])["clap"] == {"a": True}
    n0 = counter[0]

    fc.put("clap", "b", np.ones(4, np.float32), version=1)  # epoch bump
    assert fc.presence(versions, ["a", "b"])["clap"] == {"a": True, "b": True}
    assert counter[0] > n0  # miss after put
    n1 = counter[0]
    assert fc.presence(versions, ["a", "b"])["clap"] == {"a": True, "b": True}
    assert counter[0] == n1  # hit again

    assert fc.purge_old_versions("clap", 2) == 2  # epoch bump (n > 0)
    assert fc.presence(versions, ["a", "b"])["clap"] == {}
    assert counter[0] > n1  # miss after purge

    # A no-op purge (n == 0) must NOT invalidate the memo.
    assert fc.purge_old_versions("clap", 2) == 0
    n3 = counter[0]  # the no-op UPDATE itself is counted
    assert fc.presence(versions, ["a", "b"])["clap"] == {}
    assert counter[0] == n3  # still a memo hit


def test_presence_memo_different_fps_and_versions_miss(tmp_path):
    fc = _mk(tmp_path)
    fc.put("clap", "a", np.ones(4, np.float32), version=1)
    fc.clear_memory()
    counter = [0]
    install_counting_conn(fc, counter)

    assert fc.presence({"clap": 1}, ["a"])["clap"] == {"a": True}
    n0 = counter[0]

    # Different fingerprint set → miss.
    assert fc.presence({"clap": 1}, ["a", "b"])["clap"] == {"a": True}
    assert counter[0] > n0
    n1 = counter[0]

    # Same set in a different order → hit (digest sorts the fingerprints).
    assert fc.presence({"clap": 1}, ["b", "a"])["clap"] == {"a": True}
    assert counter[0] == n1

    # Different source versions (e.g. a supervised retrain) → miss.
    assert fc.presence({"clap": 2}, ["a"])["clap"] == {}
    assert counter[0] > n1


def test_presence_memo_result_isolated_from_memo(tmp_path):
    fc = _mk(tmp_path)
    fc.put("clap", "a", np.ones(4, np.float32), version=1)
    fc.clear_memory()
    counter = [0]
    install_counting_conn(fc, counter)

    versions = {"clap": 1}
    first = fc.presence(versions, ["a"])
    n0 = counter[0]
    # Aggressively mutate the returned maps.
    first["clap"]["b"] = True
    first["maest"] = {"x": True}

    assert fc.presence(versions, ["a"]) == {"clap": {"a": True}}
    assert counter[0] == n0  # memo untouched by the caller's mutations


# ── Fitted t-SNE blob persistence ─────────────────────────────


def test_tsne_fit_roundtrip_is_compressed_and_capped(tmp_path):
    fc = _mk(tmp_path)
    payload = b"some pickled fit " * 4096
    assert fc.get_tsne_fit("missing") is None
    assert fc.tsne_fit_keys() == []
    fc.put_tsne_fit("cfg", payload)
    assert fc.get_tsne_fit("cfg") == payload
    assert fc.tsne_fit_keys() == ["cfg"]
    with fc._conn() as conn:
        (stored,) = conn.execute(
            "SELECT blob FROM tsne_fit_cache WHERE config_key='cfg'"
        ).fetchone()
    assert stored.startswith(_TSNE_FIT_MAGIC_ZLIB)
    assert len(stored) < len(payload)

    for i in range(_TSNE_FIT_KEEP + 2):
        fc.put_tsne_fit(f"cfg-{i}", b"fit-%d" % i)
    with fc._conn() as conn:
        (n,) = conn.execute("SELECT COUNT(*) FROM tsne_fit_cache").fetchone()
    assert n == _TSNE_FIT_KEEP
    assert fc.get_tsne_fit("cfg") is None  # oldest evicted
    assert fc.get_tsne_fit(f"cfg-{_TSNE_FIT_KEEP + 1}") == b"fit-%d" % (
        _TSNE_FIT_KEEP + 1
    )


def test_tsne_fit_legacy_raw_blob_still_reads(tmp_path):
    fc = _mk(tmp_path)
    payload = b"legacy raw pickle"
    with fc._conn() as conn:
        conn.execute(
            "INSERT INTO tsne_fit_cache (config_key, blob, created_at) "
            "VALUES (?, ?, ?)",
            ("legacy", _TSNE_FIT_MAGIC + payload, 1.0),
        )
    assert fc.get_tsne_fit("legacy") == payload


def test_tsne_fit_corrupt_or_unknown_returns_none(tmp_path):
    fc = _mk(tmp_path)
    with fc._conn() as conn:
        conn.execute(
            "INSERT INTO tsne_fit_cache (config_key, blob, created_at) "
            "VALUES (?, ?, ?)",
            ("corrupt", _TSNE_FIT_MAGIC_ZLIB + b"not deflate", 1.0),
        )
        conn.execute(
            "INSERT INTO tsne_fit_cache (config_key, blob, created_at) "
            "VALUES (?, ?, ?)",
            ("unknown", b"XXXXpayload", 1.0),
        )
    assert fc.get_tsne_fit("corrupt") is None
    assert fc.get_tsne_fit("unknown") is None


# ── Revision-keyed layout persistence (2-D and 3-D) ────────────


def test_layout_roundtrip_2d(tmp_path):
    fc = _mk(tmp_path)
    positions = [
        {"path": "a.mp3", "x": 0.25, "y": 0.5},
        {"path": "b.mp3", "x": 0.75, "y": 1.0},
    ]
    fc.put_layout("rev-2d", positions)
    assert fc.get_layout("rev-2d") == positions


def test_layout_roundtrip_3d(tmp_path):
    fc = _mk(tmp_path)
    positions = [
        {"path": "a.mp3", "x": 0.25, "y": 0.5, "z": 0.75},
        {"path": "b.mp3", "x": 0.75, "y": 1.0, "z": 0.0},
    ]
    fc.put_layout("rev-3d", positions)
    got = fc.get_layout("rev-3d")
    assert got == positions
    assert all("z" in p for p in got)


def test_layout_paths_are_compressed_with_legacy_json_fallback(tmp_path):
    fc = _mk(tmp_path)
    paths = [f"lib/genre/track-{i:05d}.mp3" for i in range(200)]
    positions = [
        {"path": p, "x": float(i), "y": float(i)} for i, p in enumerate(paths)
    ]
    fc.put_layout("rev-new", positions)
    with fc._conn() as conn:
        stored = conn.execute(
            "SELECT paths FROM layout_cache WHERE revision='rev-new'"
        ).fetchone()[0]
    assert stored.startswith(_LAYOUT_PATHS_ZLIB_PREFIX)
    assert len(stored.encode("utf-8")) < len(json.dumps(paths).encode("utf-8"))
    assert fc.get_layout("rev-new") == positions

    # A legacy raw-JSON row written before compression still reads.
    xy = np.asarray([[float(i), float(i)] for i in range(len(paths))], dtype=np.float32)
    with fc._conn() as conn:
        conn.execute(
            "INSERT INTO layout_cache (revision, paths, xy, created_at) "
            "VALUES (?, ?, ?, ?)",
            ("rev-legacy", json.dumps(paths), xy.tobytes(), 1.0),
        )
    assert fc.get_layout("rev-legacy") == positions


def test_layout_byte_budget_prunes_oldest(tmp_path, monkeypatch):
    import hashlib

    fc = _mk(tmp_path)
    monkeypatch.setattr(feature_cache_module, "_LAYOUT_CACHE_BYTES_MAX", 1200)

    def _positions(rev: str, n: int = 20):
        paths = [
            f"lib/{hashlib.sha256(f'{rev}-{i}'.encode()).hexdigest()}.mp3"
            for i in range(n)
        ]
        return [{"path": p, "x": 0.5, "y": 0.5} for p in paths]

    fc.put_layout("rev-1", _positions("rev-1"))
    fc.put_layout("rev-2", _positions("rev-2"))
    fc.put_layout("rev-3", _positions("rev-3"))
    assert fc.get_layout("rev-1") is None
    assert fc.get_layout("rev-2") is None
    assert fc.get_layout("rev-3") == _positions("rev-3")

    # A single entry larger than the budget still survives (newest kept).
    big = _positions("big", n=200)
    fc.put_layout("rev-big", big)
    assert fc.get_layout("rev-big") == big
    with fc._conn() as conn:
        (n,) = conn.execute("SELECT COUNT(*) FROM layout_cache").fetchone()
    assert n == 1


def test_decoded_blob_is_writable_and_does_not_mutate_stored_row(tmp_path):
    fc = _mk(tmp_path)
    vec = np.arange(6, dtype=np.float32) + 1.0
    for source in ("features", "clap"):
        fc.put(source, "fp", vec, version=1)
        fc.clear_memory()
        got = fc.get(source, "fp", version=1)
        assert got is not None and got.flags.writeable
        got[:] = -1.0
        fc.clear_memory()
        again = fc.get(source, "fp", version=1)
        expected = (
            vec if source == "features" else vec.astype(np.float16).astype(np.float32)
        )
        np.testing.assert_array_equal(again, expected)


def test_layout_rejects_mismatched_blob(tmp_path):
    fc = _mk(tmp_path)
    fc.put_layout(
        "rev",
        [{"path": "a.mp3", "x": 0.5, "y": 0.5}, {"path": "b.mp3", "x": 0.5, "y": 0.5}],
    )
    # Width 4 (neither 2 nor 3) reads as a miss, not as garbage positions.
    with fc._conn() as conn:
        conn.execute(
            "UPDATE layout_cache SET xy=? WHERE revision=?",
            (np.ones(8, dtype=np.float32).tobytes(), "rev"),
        )
    assert fc.get_layout("rev") is None
    # A blob that does not divide evenly across the paths is a miss too.
    with fc._conn() as conn:
        conn.execute(
            "UPDATE layout_cache SET xy=? WHERE revision=?",
            (np.ones(3, dtype=np.float32).tobytes(), "rev"),
        )
    assert fc.get_layout("rev") is None
    # The stored path list must match the blob's row count.
    with fc._conn() as conn:
        conn.execute(
            "UPDATE layout_cache SET paths=? WHERE revision=?",
            (json.dumps(["a.mp3", "b.mp3", "c.mp3"]), "rev"),
        )
    assert fc.get_layout("rev") is None


def test_conn_does_not_reexecute_journal_mode_pragma(tmp_path) -> None:
    fc = FeatureCache(str(tmp_path / "f.db"))
    counter = [0]
    install_counting_conn(fc, counter)
    assert fc.get_meta("missing") is None
    # One SELECT only: WAL/synchronous/busy_timeout are not re-run per connection.
    assert counter[0] == 1
