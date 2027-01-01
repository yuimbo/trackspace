"""Reference-calibrated normalisation for projection source blocks.

Raw source blocks have different global geometry: 519-D near-one-hot logits, a
14-D DSP vector, and dense 512/768/1024/2304-D embeddings do not share a mean
direction or pairwise-distance spread. L2 row-normalisation alone equalises row
norms but not those differences, so the same slider weight can feel very
different per source.

This module fits one frozen transform per source and source version from a
deterministic reference sample:

* subtract the reference mean direction (centering the block on the sphere),
* L2-normalise the centered row, then
* multiply by a scalar calibrated so the reference sample's mean pairwise squared
  distance is 1.

The scalar makes a weight read as the share of typical squared distance that
source contributes; the centering removes the shared mean component that otherwise
makes cosine distances look artificially small. It deliberately does not whiten
or standardise individual columns: that would distort the cosine geometry the
map and clustering rely on and over-amplify sparse logit columns.

The stats live in ``FeatureCache`` metadata, keyed by source version, and are
frozen once the reference sample reaches ``REFERENCE_MAX_ROWS`` rows. The sample
is drawn from the cache's canonical population for that source version (all cached
rows, independent of the consumer's request/folder scope), so a folder anchor or
lens subset can never define a different reference than the whole library. While a
library is still growing toward that size, a larger sample replaces a smaller one
(so a 10-track first run does not permanently define the space); after that the
transform never drifts as tracks are added.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

log = logging.getLogger(__name__)

#: Bump when the transform math/key changes (invalidates stored artifacts).
NORMALIZATION_VERSION = 1

#: Minimum present rows needed to fit a transform; below this the source uses the
#: plain per-row L2 path. A larger sample replaces a smaller one until the max is
#: reached, after which the reference is frozen.
REFERENCE_MIN_ROWS = 64
REFERENCE_MAX_ROWS = 512

#: Guard rails: a near-constant block must not get an enormous scale factor.
MIN_DISPERSION = 1e-6
SCALE_MIN = 0.25
SCALE_MAX = 4.0

#: ``features`` has its own fixed perceptual encoding + blend and is excluded.
EXCLUDED_SOURCES = frozenset({"features"})

_TRANSFORM_CACHE_MAX = 32
_transform_cache: OrderedDict[str, "SourceTransform"] = OrderedDict()
_transform_cache_lock = threading.RLock()


@dataclass(frozen=True)
class SourceTransform:
    """A frozen per-source mean direction and dispersion scale."""

    mean: np.ndarray
    scale: float
    count: int
    source_version: int
    digest: str

    def apply(self, raw: np.ndarray) -> np.ndarray:
        """Center, L2-normalise and dispersion-scale one raw source row."""
        return self.apply_block(np.asarray(raw, dtype=np.float32).reshape(1, -1))[0]

    def apply_block(
        self, raw: np.ndarray, *, present: np.ndarray | None = None
    ) -> np.ndarray:
        """Apply the transform to aligned rows; missing rows stay zero.

        *present* is an optional boolean mask of rows that exist in the cache.
        Projection and clustering must treat a missing optional source as a zero
        block row, not as a raw zero vector run through centering.
        """
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        centered = arr - self.mean
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        out = np.zeros_like(centered, dtype=np.float32)
        nonzero = norms[:, 0] >= 1e-9
        if np.any(nonzero):
            out[nonzero] = (
                centered[nonzero] * (float(self.scale) / norms[nonzero])
            ).astype(np.float32)
        if present is not None:
            mask = np.asarray(present, dtype=bool).reshape(-1)
            if mask.size == out.shape[0]:
                out[~mask] = 0.0
        return out

    def token(self) -> str:
        return f"rn{NORMALIZATION_VERSION}:{self.digest[:12]}"


def _meta_key(source: str, source_version: int) -> str:
    return f"source_norm:v{NORMALIZATION_VERSION}:{source}:sv{int(source_version)}"


def _decode(
    raw_meta: str | None, source: str, source_version: int, dim: int
) -> SourceTransform | None:
    if not raw_meta:
        return None
    cached = _transform_cache_get(raw_meta)
    if cached is not None:
        return cached if cached.mean.size == dim else None
    try:
        obj = json.loads(raw_meta)
        if int(obj.get("v", -1)) != NORMALIZATION_VERSION:
            return None
        if obj.get("source") != source or int(obj.get("source_version", -1)) != int(
            source_version
        ):
            return None
        if int(obj.get("dim", -1)) != int(dim):
            return None
        mean = np.frombuffer(
            base64.b64decode(obj["mean"]), dtype="<f4"
        ).astype(np.float32)
        if mean.size != dim:
            return None
        scale = float(obj["scale"])
        count = int(obj["count"])
        if not np.isfinite(scale) or count <= 0:
            return None
        digest = str(obj["digest"])
    except Exception:
        log.debug("source_normalization: unreadable artifact for %s", source)
        return None
    transform = SourceTransform(mean, scale, count, int(source_version), digest)
    _transform_cache_put(raw_meta, transform)
    return transform


def _encode(
    mean: np.ndarray, scale: float, count: int, source: str, source_version: int
) -> str:
    mean = np.asarray(mean, dtype="<f4")
    digest = hashlib.sha1(
        mean.tobytes() + f"|{scale:.9g}|{count}".encode("utf-8")
    ).hexdigest()
    return json.dumps(
        {
            "v": NORMALIZATION_VERSION,
            "source": source,
            "source_version": int(source_version),
            "dim": int(mean.size),
            "count": int(count),
            "mean": base64.b64encode(mean.tobytes()).decode("ascii"),
            "scale": float(scale),
            "digest": digest,
        },
        separators=(",", ":"),
        sort_keys=True,
    )


def _transform_cache_get(key: str) -> SourceTransform | None:
    with _transform_cache_lock:
        hit = _transform_cache.get(key)
        if hit is not None:
            _transform_cache.move_to_end(key)
        return hit


def _transform_cache_put(key: str, value: SourceTransform) -> None:
    with _transform_cache_lock:
        _transform_cache[key] = value
        _transform_cache.move_to_end(key)
        while len(_transform_cache) > _TRANSFORM_CACHE_MAX:
            _transform_cache.popitem(last=False)


def reset_source_normalization_cache() -> None:
    """Drop decoded transforms (tests / config changes)."""
    with _transform_cache_lock:
        _transform_cache.clear()


def fit_source_transform(
    rows: np.ndarray, *, source_version: int = 0
) -> SourceTransform | None:
    """Fit the center + dispersion-scale transform from *rows* (n, d)."""
    arr = np.asarray(rows, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] == 0:
        return None
    mean = arr.mean(axis=0, dtype=np.float64).astype(np.float32)
    centered = arr - mean
    norms = np.linalg.norm(centered, axis=1)
    unit = np.zeros_like(centered, dtype=np.float64)
    nonzero = norms >= 1e-9
    unit[nonzero] = centered[nonzero].astype(np.float64) / norms[nonzero, None]
    k = int(arr.shape[0])
    total_norm_sq = float(np.sum(unit * unit))
    summed = unit.sum(axis=0)
    # Mean squared pairwise distance for the unit rows, computed analytically:
    # sum_{i != j} ||u_i - u_j||^2 = 2 * (k * sum_i ||u_i||^2 - ||sum_i u_i||^2).
    mean_d2 = (
        2.0 * (k * total_norm_sq - float(summed @ summed)) / (k * (k - 1))
        if k > 1
        else 0.0
    )
    if not np.isfinite(mean_d2) or mean_d2 <= MIN_DISPERSION:
        scale = 1.0
    else:
        scale = float(np.clip(1.0 / np.sqrt(mean_d2), SCALE_MIN, SCALE_MAX))
    digest = hashlib.sha1(
        mean.astype("<f4").tobytes() + f"|{scale:.9g}|{k}".encode("utf-8")
    ).hexdigest()
    return SourceTransform(mean, scale, k, int(source_version), digest)


def _canonical_sample(
    source: str,
    source_version: int,
    fingerprints: list[str],
    source_map: Mapping[str, np.ndarray],
    feature_cache: Any,
) -> tuple[Mapping[str, np.ndarray], list[str]]:
    """Return the scope-independent sample population and its fingerprints.

    ``FeatureCache.source_fingerprints`` is the canonical population for the
    source version. Caches without it (tests, lightweight stubs) fall back to the
    caller's passed scope.
    """
    fallback_fps = sorted(fp for fp in fingerprints if fp in source_map)
    lister = getattr(feature_cache, "source_fingerprints", None)
    if not callable(lister):
        return source_map, fallback_fps
    try:
        canonical_fps = sorted({str(fp) for fp in lister(source, source_version)})
    except Exception:
        return source_map, fallback_fps
    if not canonical_fps:
        return source_map, fallback_fps
    getter = getattr(feature_cache, "get_all", None)
    if callable(getter):
        try:
            rows = getter(source, canonical_fps, version=source_version)
        except Exception:
            rows = None
        if rows:
            present = [fp for fp in canonical_fps if fp in rows]
            if present:
                return rows, present
    # The cache can list canonical fingerprints but not fetch them (or returned
    # nothing): restrict caller rows to that canonical population.
    present = [fp for fp in canonical_fps if fp in source_map]
    return source_map, present


def get_source_transform(
    source: str,
    source_version: int,
    fingerprints: list[str],
    source_map: Mapping[str, np.ndarray],
    feature_cache: Any = None,
) -> SourceTransform | None:
    """Return the frozen transform for *source*, fitting/updating it when needed.

    Returns ``None`` (plain L2 path) when the cache has no metadata surface, the
    source is excluded, or too few rows exist to fit a reference. The artifact is
    stored under the cache's metadata table keyed by source + version, fitted from
    the cache's canonical population for that source version rather than the
    caller's scope; a larger sample replaces a smaller one until
    ``REFERENCE_MAX_ROWS``, then it is frozen.
    """
    if source in EXCLUDED_SOURCES or feature_cache is None:
        return None
    get_meta = getattr(feature_cache, "get_meta", None)
    set_meta = getattr(feature_cache, "set_meta", None)
    if get_meta is None or set_meta is None:
        return None

    if not source_map:
        return None
    first = np.asarray(next(iter(source_map.values()))).reshape(-1)
    dim = int(first.size)
    if dim == 0:
        return None

    key = _meta_key(source, source_version)
    existing = _decode(get_meta(key), source, source_version, dim)
    if existing is not None and existing.count >= REFERENCE_MAX_ROWS:
        return existing

    sample_map, present = _canonical_sample(
        source, source_version, fingerprints, source_map, feature_cache
    )
    usable = len(present)
    if existing is not None and usable <= existing.count:
        return existing
    if usable < REFERENCE_MIN_ROWS:
        return existing

    present.sort()
    if usable > REFERENCE_MAX_ROWS:
        idx = np.linspace(0, usable - 1, REFERENCE_MAX_ROWS).astype(np.int64)
        sample_fps = [present[i] for i in idx]
    else:
        sample_fps = present
    rows = np.stack(
        [np.asarray(sample_map[fp], dtype=np.float32).reshape(-1) for fp in sample_fps],
        axis=0,
    )
    transform = fit_source_transform(rows, source_version=source_version)
    if transform is None:
        return existing
    set_meta(
        key,
        _encode(transform.mean, transform.scale, transform.count, source, source_version),
    )
    log.info(
        "source normalization: fitted %s v%s on %d rows (scale %.3g)",
        source,
        source_version,
        transform.count,
        transform.scale,
    )
    return transform


def resolve_source_transforms(
    source_versions: Mapping[str, int],
    source_maps: Mapping[str, Mapping[str, np.ndarray]],
    fingerprints: list[str],
    feature_cache: Any = None,
) -> dict[str, "SourceTransform | None"]:
    """Resolve (and fit on first use) the frozen transform for each source map.

    One owner for the source list/order and version lookup shared by the
    projection composite gather and the clustering/similarity/folder-anchor
    weighted matrix, so every space consumes the same per-source transform.
    """
    transforms: dict[str, SourceTransform | None] = {}
    for source, smap in source_maps.items():
        if not smap:
            continue
        transforms[source] = get_source_transform(
            source,
            int(source_versions.get(source, 0)),
            fingerprints,
            smap,
            feature_cache,
        )
    return transforms
