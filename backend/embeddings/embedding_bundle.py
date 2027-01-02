"""Portable, self-describing FeatureCache embedding bundles.

A bundle carries content-addressed source rows (``fingerprint``, ``source``,
``version``, stored blob/encoding) plus provenance so another machine or a
re-rooted library copy can inherit expensive analysis without re-running the
encoders. The container uses only stdlib JSON/struct/zlib — never pickle.

Semantics:

* **Export** reads SQLite read-only (no migrations, no writes) and streams a
  framed binary body (magic, JSON header, optional zlib-compressed records).
  Each record stores the *stored* blob bytes and its encoding (``float16`` /
  ``float32``); legacy versions whose storage dtype differs from the current
  source spec are labelled via the version history below.
* **Import** validates the whole container before writing anything: magic,
  format/version, header schema, bounded sizes/dtypes, body digest, record
  count, per-source version/encoding tallies, fingerprint digest, duplicate
  rows, decompression/truncation, and provenance compatibility. Rows are then
  written in batches through :meth:`FeatureCache.put_many` (canonical float32
  decode → the current source storage dtype).
* **Compatibility**: any per-source version/spacing or storage-provenance
  mismatch raises :class:`BundleError` unless ``force=True``. Force never
  rewrites versions to the local version (so stale rows stay invisible to
  current-version reads rather than silently mixing spaces) and never bypasses
  format/corruption checks. ``supervised`` is excluded from the default source
  selection because its version is a machine-local training-run id.

CLI::

    python -m backend.embeddings.embedding_bundle export <db> <bundle> \\
        [--fingerprints-file fps.txt] [--sources clap,maest,...] \\
        [--include-supervised] [--current-only] [--no-compress]
    python -m backend.embeddings.embedding_bundle import <db> <bundle> [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import sqlite3
import struct
import sys
import tempfile
import time
import zlib
from collections import Counter
from collections.abc import Iterator, Sequence

import numpy as np

from backend.sqlite_conn import ClosingConnection, chunked

from .feature_cache import _SOURCES, FeatureCache
from .mert_layers import MERT_LAYER_SOURCES

BUNDLE_FORMAT = "trackspace-embedding-bundle"
BUNDLE_FORMAT_VERSION = 1
BUNDLE_MAGIC = b"TSEMB1\n"
_HEADER_LEN = struct.Struct(">I")
_BODY_LEN = struct.Struct(">Q")
_RECORD_LEN = struct.Struct(">HBqBI")  # fp_len, source_idx, version, enc, blob_len

_MAX_HEADER_BYTES = 16 * 1024 * 1024
_MAX_BODY_BYTES = 8 * 1024 * 1024 * 1024
_MAX_ROWS = 10_000_000
_MAX_FINGERPRINT_BYTES = 512
_MAX_BLOB_BYTES = 64 * 1024 * 1024
_CHUNK_BYTES = 1024 * 1024
_ZLIB_LEVEL = 6

_ENCODINGS = {"float32": 0, "float16": 1}
_ENCODING_NAMES = {v: k for k, v in _ENCODINGS.items()}
_DTYPES = {"float32": np.dtype("<f4"), "float16": np.dtype("<f2")}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

#: Storage-encoding history for the sources that moved to float16. Versions at
#: or above the threshold store float16; earlier versions stored float32. Current
#: versions are resolved from each source's canonical version constant below; this
#: table only lets export/import label and decode legacy rows correctly.
_FLOAT16_SINCE = {
    "clap": 5,
    "clap_segments": 5,
    "maest_layer7": 2,
    "maest_excerpts_layer7": 2,
    "mert_l19": 3,
    "mert_excerpts": 7,
    **{source: 5 for source in MERT_LAYER_SOURCES if source != "mert_l19"},
}

#: Sources exported by default: everything except ``supervised`` (its version is
#: the local training-run id and its space is head-specific; use the head bundle
#: or pass ``sources=["supervised"]`` explicitly).
DEFAULT_SOURCES = tuple(s for s in _SOURCES if s != "supervised")


class BundleError(ValueError):
    """Raised for malformed, corrupt, incompatible, or empty bundles."""


# ── Provenance / version resolution ─────────────────────────────────────


def current_source_versions(feature_cache=None) -> dict[str, int]:
    """Current cache version constants per source, plus supervised run id.

    Version constants come from the lightweight :mod:`.versions` module, so the
    bundle CLI never imports torch/librosa just to read them. ``supervised`` needs
    *feature_cache* to resolve its training-run id; without it ``0`` (no head) is
    reported.
    """
    from .versions import (
        EMBEDDING_VERSION,
        FEATURES_VERSION,
        MAEST_LAYER7_VERSION,
        MAEST_VERSION,
        MERT_VERSION,
        RHYTHM_VERSION,
        STRUCTURE_VERSION,
    )
    from .supervised import cache_version
    from backend import tempo_evidence

    versions = {
        "clap": EMBEDDING_VERSION,
        "clap_segments": EMBEDDING_VERSION,
        "clap_segment_pos": EMBEDDING_VERSION,
        "features": FEATURES_VERSION,
        "maest": MAEST_VERSION,
        "maest_logits": MAEST_VERSION,
        "maest_excerpts": MAEST_VERSION,
        "maest_excerpts_logits": MAEST_VERSION,
        "maest_layer7": MAEST_LAYER7_VERSION,
        "maest_excerpts_layer7": MAEST_LAYER7_VERSION,
        **{source: MERT_VERSION for source in MERT_LAYER_SOURCES},
        "mert_excerpts": MERT_VERSION,
        "rhythm": RHYTHM_VERSION,
        "structure": STRUCTURE_VERSION,
        "tempo_grid": tempo_evidence.VERSION,
        "supervised": cache_version(feature_cache) if feature_cache is not None else 0,
    }
    return versions


def _storage_encoding(source: str, version: int, current_version: int) -> str:
    if version == current_version:
        return _SOURCES[source].storage_dtype
    if source in _FLOAT16_SINCE:
        return "float16" if version >= _FLOAT16_SINCE[source] else "float32"
    return "float32"


# ── Binary helpers ──────────────────────────────────────────────────────


def _require_int(value, name: str, *, minimum: int = 0, maximum: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise BundleError(f"header {name!r} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        raise BundleError(f"header {name!r} out of range: {value!r}")
    return value


def _require_str(value, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise BundleError(f"header {name!r} must be a non-empty string")
    return value


def _validate_header(header: object) -> dict:
    if not isinstance(header, dict):
        raise BundleError("bundle header must be a JSON object")
    if header.get("format") != BUNDLE_FORMAT:
        raise BundleError("not a trackspace embedding bundle")
    fmt_version = header.get("format_version")
    if not isinstance(fmt_version, int) or isinstance(fmt_version, bool):
        raise BundleError("bundle format_version must be an integer")
    if fmt_version != BUNDLE_FORMAT_VERSION:
        raise BundleError(
            f"unsupported bundle format version {fmt_version} "
            f"(this build reads {BUNDLE_FORMAT_VERSION})"
        )
    compression = header.get("compression")
    if compression not in ("none", "zlib"):
        raise BundleError(f"unsupported bundle compression {compression!r}")
    created = header.get("created_at")
    if (
        not isinstance(created, (int, float))
        or isinstance(created, bool)
        or not math.isfinite(float(created))
        or float(created) < 0
    ):
        raise BundleError("header 'created_at' must be a finite non-negative number")
    for key in ("body_sha256", "fingerprints_sha256"):
        digest = header.get(key)
        if not isinstance(digest, str) or not _HEX64.match(digest):
            raise BundleError(f"header {key!r} must be a lowercase sha256 hex digest")
    row_count = _require_int(header.get("row_count"), "row_count", maximum=_MAX_ROWS)
    fingerprint_count = _require_int(
        header.get("fingerprint_count"), "fingerprint_count", maximum=_MAX_ROWS
    )
    body_size = _require_int(header.get("body_size"), "body_size", maximum=_MAX_BODY_BYTES)
    if fingerprint_count > row_count:
        raise BundleError("fingerprint_count exceeds row_count")
    if row_count == 0 and body_size != 0:
        raise BundleError("empty bundle declares non-empty body")
    if row_count > 0 and body_size == 0:
        raise BundleError("non-empty bundle declares an empty body")

    selection = header.get("selection")
    if not isinstance(selection, dict):
        raise BundleError("header 'selection' must be an object")
    fp_mode = selection.get("fingerprints")
    if fp_mode not in ("all", "explicit"):
        raise BundleError(f"invalid selection.fingerprints {fp_mode!r}")
    sel_sources = selection.get("sources")
    if (
        not isinstance(sel_sources, list)
        or not sel_sources
        or any(not isinstance(s, str) or s not in _SOURCES for s in sel_sources)
        or len(set(sel_sources)) != len(sel_sources)
    ):
        raise BundleError("selection.sources must be a unique list of known sources")
    if not isinstance(selection.get("current_versions_only"), bool):
        raise BundleError("selection.current_versions_only must be a boolean")

    sources = header.get("sources")
    if not isinstance(sources, list):
        raise BundleError("header 'sources' must be a list")
    if len(sources) > len(_SOURCES):
        raise BundleError("too many sources in header")
    seen_sources: set[str] = set()
    row_total = 0
    for entry in sources:
        if not isinstance(entry, dict):
            raise BundleError("source provenance entry must be an object")
        name = entry.get("name")
        if not isinstance(name, str) or name not in _SOURCES:
            raise BundleError(f"unknown source in bundle: {name!r}")
        if name in seen_sources:
            raise BundleError(f"duplicate source in header: {name!r}")
        seen_sources.add(name)
        rows = _require_int(entry.get("rows"), f"source {name}.rows", minimum=1)
        current_version = _require_int(
            entry.get("current_version"), f"source {name}.current_version"
        )
        if entry.get("storage_dtype") not in _DTYPES:
            raise BundleError(f"source {name} has invalid storage_dtype")
        versions = entry.get("versions")
        if not isinstance(versions, dict) or not versions:
            raise BundleError(f"source {name} has invalid versions map")
        encodings = entry.get("encodings")
        if not isinstance(encodings, dict) or not encodings:
            raise BundleError(f"source {name} has invalid encodings map")
        version_total = 0
        for k, count in versions.items():
            if not isinstance(k, str) or not k.isdigit():
                raise BundleError(f"source {name} has invalid version key {k!r}")
            version_total += _require_int(count, f"source {name}.versions[{k}]", minimum=1)
        encoding_total = 0
        for k, count in encodings.items():
            if k not in _DTYPES:
                raise BundleError(f"source {name} has unknown encoding {k!r}")
            encoding_total += _require_int(
                count, f"source {name}.encodings[{k}]", minimum=1
            )
        if version_total != rows or encoding_total != rows:
            raise BundleError(f"source {name} counts do not sum to rows")
        row_total += rows
    if row_total != row_count:
        raise BundleError(
            f"header source rows ({row_total}) do not match row_count ({row_count})"
        )
    return header


def _read_exact(stream: io.BufferedIOBase, n: int, what: str) -> bytes:
    data = stream.read(n)
    if data is None or len(data) != n:
        raise BundleError(f"truncated bundle: expected {n} bytes for {what}")
    return data


def _read_framed_header(
    path: str,
) -> tuple[dict, int, int]:
    """Read and validate the framing/header; returns (header, offset, body_len)."""
    try:
        size = os.path.getsize(path)
        f = open(path, "rb")
    except OSError as exc:
        raise BundleError(f"could not open bundle: {exc}") from exc
    with f:
        if _read_exact(f, len(BUNDLE_MAGIC), "magic") != BUNDLE_MAGIC:
            raise BundleError("not a trackspace embedding bundle (bad magic)")
        header_len = _HEADER_LEN.unpack(_read_exact(f, _HEADER_LEN.size, "header length"))[0]
        if header_len <= 0 or header_len > _MAX_HEADER_BYTES:
            raise BundleError(f"bundle header length out of range: {header_len}")
        raw_header = _read_exact(f, header_len, "header")
        try:
            header_obj = json.loads(raw_header.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BundleError(f"bundle header is not valid JSON: {exc}") from exc
        header = _validate_header(header_obj)
        body_len = _BODY_LEN.unpack(_read_exact(f, _BODY_LEN.size, "body length"))[0]
        offset = f.tell()
        if offset + body_len != size:
            raise BundleError(
                "bundle body length does not match file size "
                f"(expected {body_len} body bytes, file has {size - offset})"
            )
    return header, offset, body_len


def _iter_body_chunks(
    f: io.BufferedIOBase, header: dict, body_len: int
) -> Iterator[bytes]:
    compression = header["compression"]
    if compression == "none":
        remaining = body_len
        while remaining > 0:
            chunk = f.read(min(_CHUNK_BYTES, remaining))
            if not chunk:
                raise BundleError("truncated bundle body")
            remaining -= len(chunk)
            yield chunk
        return
    dec = zlib.decompressobj()
    total_in = 0
    while total_in < body_len:
        chunk = f.read(min(_CHUNK_BYTES, body_len - total_in))
        if not chunk:
            raise BundleError("truncated compressed bundle body")
        total_in += len(chunk)
        while chunk:
            try:
                out = dec.decompress(chunk, _CHUNK_BYTES)
            except zlib.error as exc:
                raise BundleError(f"corrupt compressed bundle body: {exc}") from exc
            if out:
                yield out
            chunk = dec.unconsumed_tail
    if not dec.eof:
        raise BundleError("truncated compressed bundle body")
    if dec.unused_data:
        raise BundleError("trailing data after compressed bundle body")
    try:
        tail = dec.flush()
    except zlib.error as exc:
        raise BundleError(f"corrupt compressed bundle body: {exc}") from exc
    if tail:
        yield tail


class _BodyReader:
    """Chunk-backed exact reader over the uncompressed body."""

    def __init__(self, chunks: Iterator[bytes], expected_size: int) -> None:
        self._chunks = iter(chunks)
        self._buf = bytearray()
        self._offset = 0
        self._total = 0
        self._expected = expected_size
        self._done = False

    def _pump(self) -> bool:
        if self._done:
            return False
        try:
            chunk = next(self._chunks)
        except StopIteration:
            self._done = True
            return False
        if not chunk:
            return True
        self._total += len(chunk)
        if self._total > self._expected:
            raise BundleError("bundle body exceeds declared size")
        self._buf.extend(chunk)
        return True

    def read_exact(self, n: int) -> bytes:
        if n < 0 or n > _MAX_BLOB_BYTES + _MAX_FINGERPRINT_BYTES + _RECORD_LEN.size:
            raise BundleError(f"requested body read out of range: {n}")
        while len(self._buf) - self._offset < n:
            if self._offset:
                del self._buf[: self._offset]
                self._offset = 0
            if not self._pump():
                raise BundleError("truncated bundle body")
        out = bytes(self._buf[self._offset : self._offset + n])
        self._offset += n
        return out

    def finish(self) -> None:
        if len(self._buf) > self._offset:
            raise BundleError("trailing bytes in bundle body")
        while not self._done:
            if self._pump():
                if len(self._buf) > self._offset:
                    raise BundleError("trailing bytes in bundle body")
        if self._total != self._expected:
            raise BundleError(
                f"bundle body size mismatch (expected {self._expected}, got {self._total})"
            )


def _open_body(path: str, header: dict, offset: int, body_len: int):
    """Return (file, _BodyReader) over the validated body, hashing as it streams."""
    f = open(path, "rb")
    f.seek(offset)
    hasher = hashlib.sha256()
    expected = header["body_size"]

    def hashed_chunks() -> Iterator[bytes]:
        emitted = 0
        for chunk in _iter_body_chunks(f, header, body_len):
            emitted += len(chunk)
            if emitted > expected:
                raise BundleError("bundle body exceeds declared size")
            hasher.update(chunk)
            yield chunk
        if emitted != expected:
            raise BundleError(
                f"bundle body size mismatch (expected {expected}, got {emitted})"
            )

    reader = _BodyReader(hashed_chunks(), expected)
    return f, reader, hasher


def _iter_records(header: dict, reader: _BodyReader) -> Iterator[tuple[str, str, int, str, bytes]]:
    sources = header["sources"]
    names = [entry["name"] for entry in sources]
    for i in range(header["row_count"]):
        fp_len, source_idx, version, enc_code, blob_len = _RECORD_LEN.unpack(
            reader.read_exact(_RECORD_LEN.size)
        )
        if fp_len < 1 or fp_len > _MAX_FINGERPRINT_BYTES:
            raise BundleError(f"record {i}: invalid fingerprint length {fp_len}")
        if source_idx >= len(names):
            raise BundleError(f"record {i}: source index out of range")
        if enc_code not in _ENCODING_NAMES:
            raise BundleError(f"record {i}: unknown encoding code {enc_code}")
        if blob_len < 1 or blob_len > _MAX_BLOB_BYTES:
            raise BundleError(f"record {i}: blob length out of range {blob_len}")
        encoding = _ENCODING_NAMES[enc_code]
        itemsize = _DTYPES[encoding].itemsize
        if blob_len % itemsize != 0:
            raise BundleError(
                f"record {i}: blob length {blob_len} not divisible by "
                f"{encoding} element size {itemsize}"
            )
        raw_fp = reader.read_exact(fp_len)
        try:
            fp = raw_fp.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise BundleError(f"record {i}: fingerprint is not valid UTF-8") from exc
        if not fp:
            raise BundleError(f"record {i}: empty fingerprint")
        blob = reader.read_exact(blob_len)
        yield fp, names[source_idx], version, encoding, blob
    reader.finish()


def _validate_body(
    path: str, header: dict, offset: int, body_len: int
) -> set[str]:
    """Full pre-write validation pass over the body; returns the fingerprint set."""
    expected_sources = {
        entry["name"]: entry for entry in header["sources"]
    }
    tally: dict[str, dict] = {
        name: {"rows": 0, "versions": Counter(), "encodings": Counter()}
        for name in expected_sources
    }
    fps: set[str] = set()
    seen_rows: set[tuple[str, str]] = set()
    f, reader, hasher = _open_body(path, header, offset, body_len)
    try:
        for fp, source, version, encoding, _blob in _iter_records(header, reader):
            if version < 0 or version > 2**63 - 1:
                raise BundleError(f"invalid version {version} for {source}")
            row_key = (source, fp)
            if row_key in seen_rows:
                raise BundleError(f"duplicate row in bundle: {source}/{fp}")
            seen_rows.add(row_key)
            fps.add(fp)
            entry = tally[source]
            entry["rows"] += 1
            entry["versions"][version] += 1
            entry["encodings"][encoding] += 1
    finally:
        f.close()
    if hasher.hexdigest() != header["body_sha256"]:
        raise BundleError("bundle body checksum mismatch")
    for name, entry in expected_sources.items():
        got = tally[name]
        if got["rows"] != entry["rows"]:
            raise BundleError(f"source {name}: rows do not match header")
        if {int(k): v for k, v in entry["versions"].items()} != dict(got["versions"]):
            raise BundleError(f"source {name}: versions do not match header")
        if dict(entry["encodings"]) != dict(got["encodings"]):
            raise BundleError(f"source {name}: encodings do not match header")
    if len(fps) != header["fingerprint_count"]:
        raise BundleError("fingerprint count does not match header")
    digest = hashlib.sha256("\n".join(sorted(fps)).encode("utf-8")).hexdigest()
    if digest != header["fingerprints_sha256"]:
        raise BundleError("fingerprint digest mismatch")
    return fps


# ── Export ──────────────────────────────────────────────────────────────


def _normalise_sources(sources: Sequence[str] | None) -> list[str]:
    if sources is None:
        return list(DEFAULT_SOURCES)
    requested = {str(s) for s in sources}
    if not requested:
        raise BundleError("no sources selected")
    unknown = sorted(requested - set(_SOURCES))
    if unknown:
        raise BundleError(f"unknown source(s): {', '.join(unknown)}")
    return [s for s in _SOURCES if s in requested]


def _table_columns(conn: sqlite3.Connection) -> set[str]:
    return {row[1] for row in conn.execute("PRAGMA table_info(audio_features)")}


def _read_supervised_version(conn: sqlite3.Connection) -> int:
    try:
        row = conn.execute(
            "SELECT value FROM feature_meta WHERE key='supervised_run_id'"
        ).fetchone()
    except sqlite3.Error:
        return 0
    try:
        return int(row[0]) if row and row[0] is not None else 0
    except (TypeError, ValueError):
        return 0


def _iter_export_rows(
    conn: sqlite3.Connection,
    columns: set[str],
    source: str,
    fingerprints: list[str] | None,
) -> Iterator[tuple[str, bytes, int]]:
    spec = _SOURCES[source]
    if spec.blob_col not in columns or spec.version_col not in columns:
        return
    blob_col = spec.blob_col
    version_col = spec.version_col
    if fingerprints is None:
        cursor = conn.execute(
            f"SELECT fingerprint, {blob_col}, {version_col} FROM audio_features "
            f"WHERE length({blob_col}) > 0 ORDER BY fingerprint"
        )
        for fp, blob, version in cursor:
            if blob:
                yield str(fp), bytes(blob), int(version or 0)
        return
    for batch, placeholders in chunked(fingerprints):
        rows = conn.execute(
            f"SELECT fingerprint, {blob_col}, {version_col} FROM audio_features "
            f"WHERE fingerprint IN ({placeholders}) AND length({blob_col}) > 0 "
            "ORDER BY fingerprint",
            batch,
        ).fetchall()
        for fp, blob, version in rows:
            if blob:
                yield str(fp), bytes(blob), int(version or 0)


def _write_record(
    fh: io.BufferedWriter,
    *,
    fp: str,
    source_idx: int,
    version: int,
    encoding: str,
    blob: bytes,
) -> None:
    fp_bytes = fp.encode("utf-8")
    if not fp_bytes or len(fp_bytes) > _MAX_FINGERPRINT_BYTES:
        raise BundleError(f"invalid fingerprint length for {fp!r}")
    if not blob or len(blob) > _MAX_BLOB_BYTES:
        raise BundleError(f"blob length out of range for {source_idx}/{fp}")
    itemsize = _DTYPES[encoding].itemsize
    if len(blob) % itemsize != 0:
        raise BundleError(f"blob length not divisible by {encoding} itemsize")
    fh.write(
        _RECORD_LEN.pack(
            len(fp_bytes), source_idx, int(version), _ENCODINGS[encoding], len(blob)
        )
    )
    fh.write(fp_bytes)
    fh.write(blob)


def export_bundle(
    db_path: str,
    bundle_path: str,
    *,
    fingerprints: Sequence[str] | None = None,
    sources: Sequence[str] | None = None,
    compress: bool = True,
    current_versions_only: bool = False,
) -> dict:
    """Write a portable bundle from *db_path* (read-only) to *bundle_path*."""
    selected_sources = _normalise_sources(sources)
    if fingerprints is not None:
        fps_list = list(dict.fromkeys(str(f) for f in fingerprints if str(f)))
        if not fps_list:
            raise BundleError("fingerprints selection is empty")
        for fp in fps_list:
            if len(fp.encode("utf-8")) > _MAX_FINGERPRINT_BYTES:
                raise BundleError(f"fingerprint too long: {fp[:32]!r}…")
    else:
        fps_list = None
    if not os.path.exists(db_path):
        raise BundleError(f"cache database not found: {db_path}")
    bundle_path = os.path.abspath(bundle_path)
    parent = os.path.dirname(bundle_path) or "."
    if not os.path.isdir(parent):
        raise BundleError(f"bundle output directory does not exist: {parent}")

    local_versions = current_source_versions()
    temp_paths: list[str] = []
    try:
        body_fd, body_path = tempfile.mkstemp(prefix=".tsb-body-", dir=parent)
        temp_paths.append(body_path)
        os.close(body_fd)
        body_hasher = hashlib.sha256()
        body_size = 0
        row_count = 0
        fps_seen: set[str] = set()
        source_stats: list[dict] = []

        uri = "file:" + _sqlite_uri_path(os.path.abspath(db_path)) + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            conn.execute("PRAGMA busy_timeout=30000")
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='audio_features'"
            ).fetchone()
            if not exists:
                raise BundleError("cache database has no audio_features table")
            columns = _table_columns(conn)
            supervised_version = (
                _read_supervised_version(conn)
                if "supervised" in selected_sources
                else None
            )
            versions_map = dict(local_versions)
            if supervised_version is not None:
                versions_map["supervised"] = supervised_version

            with open(body_path, "wb") as body_fh:
                for source in selected_sources:
                    current_version = int(versions_map[source])
                    versions_ctr: Counter[int] = Counter()
                    enc_ctr: Counter[str] = Counter()
                    source_rows = 0
                    source_idx = len(source_stats)
                    for fp, blob, version in _iter_export_rows(
                        conn, columns, source, fps_list
                    ):
                        if current_versions_only and version != current_version:
                            continue
                        encoding = _storage_encoding(source, version, current_version)
                        _write_record(
                            body_fh,
                            fp=fp,
                            source_idx=source_idx,
                            version=version,
                            encoding=encoding,
                            blob=blob,
                        )
                        versions_ctr[int(version)] += 1
                        enc_ctr[encoding] += 1
                        source_rows += 1
                        row_count += 1
                        fps_seen.add(fp)
                    if source_rows:
                        source_stats.append(
                            {
                                "name": source,
                                "rows": source_rows,
                                "versions": {
                                    str(v): int(c)
                                    for v, c in sorted(versions_ctr.items())
                                },
                                "encodings": dict(sorted(enc_ctr.items())),
                                "storage_dtype": _SOURCES[source].storage_dtype,
                                "current_version": current_version,
                            }
                        )
        finally:
            conn.close()

        if row_count == 0:
            raise BundleError("no rows matched the export selection")
        if row_count > _MAX_ROWS:
            raise BundleError(f"bundle would contain too many rows ({row_count})")

        # Compute the body digest/size from the temp file in streaming chunks.
        with open(body_path, "rb") as body_fh:
            while True:
                chunk = body_fh.read(_CHUNK_BYTES)
                if not chunk:
                    break
                body_hasher.update(chunk)
                body_size += len(chunk)
        if body_size > _MAX_BODY_BYTES:
            raise BundleError(f"bundle body too large ({body_size} bytes)")
        fp_digest = hashlib.sha256(
            "\n".join(sorted(fps_seen)).encode("utf-8")
        ).hexdigest()

        header = {
            "format": BUNDLE_FORMAT,
            "format_version": BUNDLE_FORMAT_VERSION,
            "created_at": time.time(),
            "compression": "zlib" if compress else "none",
            "row_count": row_count,
            "fingerprint_count": len(fps_seen),
            "body_size": body_size,
            "body_sha256": body_hasher.hexdigest(),
            "fingerprints_sha256": fp_digest,
            "selection": {
                "fingerprints": "all" if fps_list is None else "explicit",
                "sources": selected_sources,
                "current_versions_only": bool(current_versions_only),
            },
            "sources": source_stats,
        }
        header_bytes = json.dumps(
            header, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        if len(header_bytes) > _MAX_HEADER_BYTES:
            raise BundleError("bundle header too large")

        # Prepare the payload temp: compressed copy of body, or the body itself.
        if compress:
            payload_fd, payload_path = tempfile.mkstemp(prefix=".tsb-payload-", dir=parent)
            temp_paths.append(payload_path)
            payload_size = 0
            with open(body_path, "rb") as src, os.fdopen(payload_fd, "wb") as dst:
                comp = zlib.compressobj(_ZLIB_LEVEL)
                while True:
                    chunk = src.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    out = comp.compress(chunk)
                    if out:
                        dst.write(out)
                        payload_size += len(out)
                tail = comp.flush()
                if tail:
                    dst.write(tail)
                    payload_size += len(tail)
        else:
            payload_path = body_path
            payload_size = body_size

        final_fd, final_tmp = tempfile.mkstemp(prefix=".tsb-final-", dir=parent)
        temp_paths.append(final_tmp)
        with os.fdopen(final_fd, "wb") as out_fh, open(payload_path, "rb") as src:
            out_fh.write(BUNDLE_MAGIC)
            out_fh.write(_HEADER_LEN.pack(len(header_bytes)))
            out_fh.write(header_bytes)
            out_fh.write(_BODY_LEN.pack(payload_size))
            while True:
                chunk = src.read(_CHUNK_BYTES)
                if not chunk:
                    break
                out_fh.write(chunk)
        os.replace(final_tmp, bundle_path)
        temp_paths.remove(final_tmp)
        return {
            "header": header,
            "bundle_bytes": os.path.getsize(bundle_path),
            "body_bytes": body_size,
            "payload_bytes": payload_size,
        }
    except OSError as exc:
        raise BundleError(f"bundle export failed: {exc}") from exc
    finally:
        for path in temp_paths:
            try:
                os.unlink(path)
            except OSError:
                pass


def _sqlite_uri_path(path: str) -> str:
    # sqlite URI filenames percent-encode '?' and '#'; spaces are fine but quote
    # them anyway for portability.
    from urllib.parse import quote

    return quote(path, safe="/:")


# ── Import ──────────────────────────────────────────────────────────────


def read_bundle_header(path: str) -> dict:
    """Parse and validate a bundle's header/framing without reading its body."""
    header, _offset, _body_len = _read_framed_header(path)
    return header


def _provenance_mismatches(header: dict, local: dict[str, int]) -> list[str]:
    mismatches: list[str] = []
    for entry in header["sources"]:
        source = entry["name"]
        expected = int(local[source])
        if int(entry["current_version"]) != expected:
            mismatches.append(
                f"{source}: exported under cache version "
                f"{entry['current_version']}, local expects {expected}"
            )
        for version_str, count in entry["versions"].items():
            version = int(version_str)
            if version != expected:
                mismatches.append(
                    f"{source}: {count} row(s) at version {version}, "
                    f"local expects {expected}"
                )
        local_dtype = _SOURCES[source].storage_dtype
        if entry["storage_dtype"] != local_dtype:
            mismatches.append(
                f"{source}: bundle storage dtype {entry['storage_dtype']!r} "
                f"differs from local {local_dtype!r}"
            )
    return mismatches


def provenance_mismatches(header: dict, feature_cache=None) -> list[str]:
    """List per-source version/provenance mismatches against the local code."""
    return _provenance_mismatches(header, current_source_versions(feature_cache))


def _read_supervised_run_id_readonly(db_path: str) -> int:
    if not os.path.exists(db_path):
        return 0
    try:
        uri = "file:" + _sqlite_uri_path(os.path.abspath(db_path)) + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
    except sqlite3.Error:
        return 0
    try:
        row = conn.execute(
            "SELECT value FROM feature_meta WHERE key='supervised_run_id'"
        ).fetchone()
    except sqlite3.Error:
        return 0
    finally:
        conn.close()
    try:
        return int(row[0]) if row and row[0] is not None else 0
    except (TypeError, ValueError):
        return 0


def _decode_record_blob(blob: bytes, encoding: str) -> np.ndarray:
    dtype = _DTYPES[encoding]
    if len(blob) % dtype.itemsize != 0:
        raise BundleError("blob length not divisible by element size")
    arr = np.frombuffer(blob, dtype=dtype)
    if encoding == "float16":
        return arr.astype(np.float32)
    return arr.astype(np.float32, copy=True)


def import_bundle(
    db_path: str,
    bundle_path: str,
    *,
    force: bool = False,
    batch_size: int = 500,
) -> dict:
    """Validate and import *bundle_path* into the FeatureCache at *db_path*."""
    if batch_size < 1:
        raise BundleError("batch_size must be >= 1")
    header, offset, body_len = _read_framed_header(bundle_path)
    if header["row_count"] == 0:
        raise BundleError("bundle is empty (no rows)")

    # Full pre-write validation: reject corrupt/truncated bundles before touching
    # the target database or writing a single row.
    _validate_body(bundle_path, header, offset, body_len)

    local_versions = current_source_versions(None)
    if any(e["name"] == "supervised" for e in header["sources"]):
        local_versions["supervised"] = _read_supervised_run_id_readonly(str(db_path))
    mismatches = _provenance_mismatches(header, local_versions)
    if mismatches and not force:
        preview = "; ".join(mismatches[:4])
        more = f" (+{len(mismatches) - 4} more)" if len(mismatches) > 4 else ""
        raise BundleError(
            f"incompatible bundle provenance (use force=True to import anyway): "
            f"{preview}{more}"
        )
    cache = FeatureCache(str(db_path))

    imported_sources: Counter[str] = Counter()
    imported_fps: set[str] = set()
    rows_imported = 0
    batch: list[tuple[str, str, np.ndarray, int]] = []
    f, reader, hasher = _open_body(bundle_path, header, offset, body_len)
    try:
        for fp, source, version, encoding, blob in _iter_records(header, reader):
            batch.append((source, fp, _decode_record_blob(blob, encoding), version))
            if len(batch) >= batch_size:
                cache.put_many(batch)
                for s, _fp, _arr, _v in batch:
                    imported_sources[s] += 1
                imported_fps.update(item[1] for item in batch)
                rows_imported += len(batch)
                batch.clear()
        if batch:
            cache.put_many(batch)
            for s, _fp, _arr, _v in batch:
                imported_sources[s] += 1
            imported_fps.update(item[1] for item in batch)
            rows_imported += len(batch)
            batch.clear()
    finally:
        f.close()
    if hasher.hexdigest() != header["body_sha256"]:
        raise BundleError("bundle changed during import (checksum mismatch)")
    if rows_imported != header["row_count"]:
        raise BundleError("import row count mismatch")
    return {
        "rows_imported": rows_imported,
        "fingerprints": len(imported_fps),
        "sources": dict(sorted(imported_sources.items())),
        "forced": bool(mismatches),
        "mismatches": mismatches,
        "header": header,
    }


# ── CLI ─────────────────────────────────────────────────────────────────


def _read_fingerprints_file(path: str) -> list[str]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            lines = fh.readlines()
    except OSError as exc:
        raise BundleError(f"could not read fingerprints file: {exc}") from exc
    fps = [
        line.strip()
        for line in lines
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not fps:
        raise BundleError("fingerprints file contains no fingerprints")
    return fps


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backend.embeddings.embedding_bundle",
        description="Export/import a portable FeatureCache embedding bundle.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_export = sub.add_parser("export", help="export cache rows to a bundle")
    p_export.add_argument("db", help="FeatureCache SQLite database")
    p_export.add_argument("bundle", help="output bundle path")
    p_export.add_argument(
        "--fingerprints-file",
        help="newline-separated fingerprints to include (default: all)",
    )
    p_export.add_argument(
        "--sources",
        help="comma-separated source names (default: all except supervised)",
    )
    p_export.add_argument(
        "--include-supervised",
        action="store_true",
        help="include the folder-supervised head source",
    )
    p_export.add_argument(
        "--current-only",
        action="store_true",
        help="skip rows whose version differs from the current code version",
    )
    p_export.add_argument(
        "--no-compress",
        action="store_true",
        help="store the body uncompressed",
    )

    p_import = sub.add_parser("import", help="import a bundle into a cache")
    p_import.add_argument("db", help="FeatureCache SQLite database")
    p_import.add_argument("bundle", help="input bundle path")
    p_import.add_argument(
        "--force",
        action="store_true",
        help="import despite version/provenance mismatches",
    )
    p_import.add_argument(
        "--batch-size", type=int, default=500, help="rows per write batch"
    )

    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            if args.sources is not None:
                sources = [s.strip() for s in args.sources.split(",") if s.strip()]
                if args.include_supervised and "supervised" not in sources:
                    sources.append("supervised")
            elif args.include_supervised:
                sources = list(_SOURCES)
            else:
                sources = None
            fingerprints = (
                _read_fingerprints_file(args.fingerprints_file)
                if args.fingerprints_file
                else None
            )
            result = export_bundle(
                args.db,
                args.bundle,
                fingerprints=fingerprints,
                sources=sources,
                compress=not args.no_compress,
                current_versions_only=args.current_only,
            )
            header = result["header"]
            summary = {
                "bundle": args.bundle,
                "rows": header["row_count"],
                "fingerprints": header["fingerprint_count"],
                "sources": {e["name"]: e["rows"] for e in header["sources"]},
                "body_bytes": result["body_bytes"],
                "payload_bytes": result["payload_bytes"],
                "bundle_bytes": result["bundle_bytes"],
                "compression": header["compression"],
            }
            print(json.dumps(summary, indent=2))
            return 0
        result = import_bundle(
            args.db,
            args.bundle,
            force=args.force,
            batch_size=args.batch_size,
        )
        if result["forced"]:
            print(
                "WARNING: forced import despite provenance mismatch: "
                + "; ".join(result["mismatches"]),
                file=sys.stderr,
            )
        summary = {
            "rows_imported": result["rows_imported"],
            "fingerprints": result["fingerprints"],
            "sources": result["sources"],
            "forced": result["forced"],
        }
        print(json.dumps(summary, indent=2))
        return 0
    except BundleError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
