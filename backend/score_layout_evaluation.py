#!/usr/bin/env python3
"""Score already-generated layout-evaluation artifacts with the fidelity harness.

Reads the artifacts under ``<data-dir>/layout-evaluation/**`` (never regenerates
a map) and scores each map's stored ``positions`` against the canonical PCA50
reference of its own input weights, using the same untimed quality metrics as
``benchmark_layout_scaling`` plus trustworthiness and near-duplicate collapse
from :mod:`backend.embeddings.layout_fidelity`.

The reference matrix is re-gathered from the current caches because artifacts
do not store the high-dimensional embeddings. If the cache changed since an
artifact was generated, its archived fingerprint is recorded alongside the
current reference count/fingerprint so the comparison is explicit.

Usage::

    python -m backend.score_layout_evaluation [--data-dir DIR]
        [--sets base,budget,...] [--output FILE] [--seed 42]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import OrderedDict
from typing import Any

import numpy as np

from backend.benchmark_layout_scaling import broad_distance_spearman
from backend.cache import TrackCache
from backend.embeddings.feature_cache import (
    LIBRARY_MEMORY_BYTES,
    LIBRARY_MEMORY_ENTRIES,
    FeatureCache,
)
from backend.embeddings.layout import prepare_projection_input
from backend.embeddings.layout_evaluation import (
    GALLERY_SETS,
    _atomic_write_json,
    _backend_info,
    dataset_fingerprint,
    pca_reduce,
)
from backend.embeddings.layout_fidelity import (
    near_duplicate_collapse,
    neighbourhood_recall,
    trustworthiness,
)
from backend.embeddings.projection_config import (
    FROZEN_FEATURE_MASK,
    FROZEN_SOURCES,
    FROZEN_SOURCE_WEIGHTS,
    required_sources_for,
)
from backend.precompute_layout_evaluation import _data_dir, load_infos
from backend.services.roots_registry import load_roots_state
from backend.tuning import FROZEN_FEATURES_BLEND

#: The sets named in the open layout-evaluation TODO. ``base`` lives in the
#: gallery root directory; every other set lives in its own subdirectory.
DEFAULT_SETS = (
    "base",
    "budget",
    "scale",
    "early",
    "mixes",
    "ablation",
    "hierarchy",
    "hierarchy-budget",
    "hierarchy-depth",
)

SCORE_CONFIG = {
    "high_dim": "PCA50 (canonical pca_reduce, same seed as the fits)",
    "sample": 256,
    "k_recall": 10,
    "k_recall_100": 100,
    "k_trustworthiness": 10,
    "broad_pairs": 2048,
    "metric": "euclidean",
    "scope": "each stored artifact map; indicative, not proof of global quality",
}


def _weight_key(weights: dict[str, float]) -> tuple[tuple[str, float], ...]:
    """Canonical hashable key for a complete source-weight vector."""
    return tuple(sorted((str(k), round(float(v), 12)) for k, v in weights.items()))


def _paths_key(paths: list[str]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.encode("utf-8", "replace"))
        h.update(b"\0")
    return h.hexdigest()


def _positions_to_coords(artifact: dict) -> tuple[list[str], np.ndarray]:
    """Extract ordered paths and finite coordinates from one artifact dict."""
    positions = artifact.get("positions")
    if not isinstance(positions, list) or not positions:
        raise ValueError("artifact has no positions")
    dims = int(artifact.get("dims", 2))
    if dims not in (2, 3):
        raise ValueError(f"unsupported dims {dims!r}")
    paths: list[str] = []
    coords = np.empty((len(positions), dims), dtype=np.float32)
    for i, pos in enumerate(positions):
        if not isinstance(pos, dict) or not isinstance(pos.get("path"), str):
            raise ValueError(f"malformed position at index {i}")
        x, y = pos.get("x"), pos.get("y")
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            raise ValueError(f"non-numeric x/y at index {i}")
        vals = [x, y]
        if dims == 3:
            z = pos.get("z")
            if not isinstance(z, (int, float)):
                raise ValueError(f"missing/non-numeric z at index {i}")
            vals.append(z)
        arr = np.asarray(vals, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"non-finite position at index {i}")
        coords[i] = arr.astype(np.float32)
        paths.append(pos["path"])
    return paths, coords


def score_map(
    high_dim: np.ndarray,
    low_dim: np.ndarray,
    *,
    seed: int = 42,
    pair_seed: int | None = None,
) -> dict[str, Any]:
    """Score one low-dimensional map against its high-dimensional reference.

    Uses the shared fidelity harness (recall@10/@100, trustworthiness,
    near-duplicate collapse) and the scaling benchmark's broad-distance
    Spearman. *pair_seed* defaults to ``seed + 1000`` — the benchmark's seed for
    a single-size (full-cohort-only) run.
    """
    if pair_seed is None:
        pair_seed = int(seed) + 1000
    sample = int(SCORE_CONFIG["sample"])
    return {
        "fidelity": neighbourhood_recall(
            high_dim, low_dim, k=10, sample=sample, seed=seed
        ),
        "fidelity100": neighbourhood_recall(
            high_dim, low_dim, k=100, sample=sample, seed=seed
        ),
        "broad_distance_spearman": broad_distance_spearman(
            high_dim, low_dim, n_pairs=2048, seed=pair_seed
        ),
        "trustworthiness": trustworthiness(
            high_dim, low_dim, k=10, sample=sample, seed=seed
        ),
        "near_duplicate_collapse": near_duplicate_collapse(
            high_dim, low_dim, sample=sample, seed=seed
        ),
    }


def load_set_artifacts(
    set_dir: str,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Load completed recipe artifacts from one gallery set directory.

    Returns ``(manifest, entries)`` where each entry has the recipe id, artifact
    dict, paths, coordinates and effective source weights. Incomplete or
    unreadable recipes are skipped (recorded in the manifest, not scored).
    """
    manifest_path = os.path.join(set_dir, "manifest.json")
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, ValueError):
        return None, []
    if not isinstance(manifest, dict):
        return None, []
    default_weights = manifest.get("source_weights") or dict(FROZEN_SOURCE_WEIGHTS)
    entries: list[dict[str, Any]] = []
    for rid, rmeta in (manifest.get("recipes") or {}).items():
        if not isinstance(rmeta, dict) or rmeta.get("status") != "complete":
            continue
        fname = rmeta.get("file") or f"{rid}.json"
        try:
            with open(os.path.join(set_dir, fname), "r", encoding="utf-8") as f:
                artifact = json.load(f)
        except (OSError, ValueError):
            continue
        if not isinstance(artifact, dict):
            continue
        try:
            paths, coords = _positions_to_coords(artifact)
        except ValueError:
            continue
        weights = artifact.get("source_weights") or default_weights
        entries.append(
            {
                "id": rid,
                "artifact": artifact,
                "paths": paths,
                "coords": coords,
                "source_weights": {str(k): float(v) for k, v in weights.items()},
            }
        )
    return manifest, entries


def _gather_matrix(
    weights: dict[str, float],
    infos: list[dict],
    feature_cache: Any,
) -> tuple[list[str], np.ndarray, str]:
    inp = prepare_projection_input(
        infos,
        feature_cache,
        sources=FROZEN_SOURCES,
        feature_mask=FROZEN_FEATURE_MASK.copy(),
        features_blend=FROZEN_FEATURES_BLEND,
        source_weights=dict(weights),
        required_sources=required_sources_for(FROZEN_SOURCES),
    )
    return list(inp.paths), inp.mat, inp.comp_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score existing layout-evaluation artifacts (no map regeneration)."
    )
    parser.add_argument("--data-dir", default=None, help="Cache dir holding roots.json + audio_features.db (default: data/)")
    parser.add_argument("--sets", default=",".join(DEFAULT_SETS), help="Comma-separated gallery set names (default: the TODO's missing sets)")
    parser.add_argument("--output", default=None, help="JSON output path (default: <data-dir>/layout-evaluation/artifact-fidelity.json)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_names = [s.strip() for s in args.sets.split(",") if s.strip()]
    if not set_names:
        raise SystemExit("--sets must list at least one gallery set")
    unknown = [s for s in set_names if s not in GALLERY_SETS]
    if unknown:
        raise SystemExit(
            f"unknown set(s): {', '.join(unknown)} "
            f"(allowed: {', '.join(GALLERY_SETS)})"
        )

    data_dir = os.path.abspath(args.data_dir or _data_dir())
    gallery_dir = os.path.join(data_dir, "layout-evaluation")
    output = os.path.abspath(args.output or os.path.join(gallery_dir, "artifact-fidelity.json"))

    roots: OrderedDict[str, str] = OrderedDict()
    root_roles: OrderedDict[str, str] = OrderedDict()
    state_path = os.path.join(data_dir, "roots.json")
    if not os.path.exists(state_path):
        raise SystemExit(f"no roots.json at {state_path}")
    load_roots_state(roots, state_path, default_root=None, root_roles=root_roles)
    if not roots:
        raise SystemExit("no library roots configured (roots.json is empty)")

    feature_cache = FeatureCache(
        os.path.join(data_dir, "audio_features.db"),
        max_memory=LIBRARY_MEMORY_ENTRIES,
        max_memory_bytes=LIBRARY_MEMORY_BYTES,
    )
    track_cache = TrackCache(os.path.join(data_dir, "track_cache.db"))
    infos, n_mp3s = load_infos(roots, track_cache, root_roles)
    if not infos:
        raise SystemExit("no cached track fingerprints found under the library roots")

    # Load every set's artifacts first so unique weight variants are known.
    loaded: dict[str, tuple[str, dict | None, list[dict]]] = {}
    for name in set_names:
        directory = GALLERY_SETS[name].directory
        set_dir = os.path.join(gallery_dir, directory) if directory else gallery_dir
        manifest, entries = load_set_artifacts(set_dir)
        if manifest is None:
            raise SystemExit(f"no readable manifest for set {name!r} at {set_dir}")
        loaded[name] = (set_dir, manifest, entries)

    weight_keys: dict[tuple[tuple[str, float], ...], dict[str, float]] = {}
    for _name, (_set_dir, _manifest, entries) in loaded.items():
        for e in entries:
            wk = _weight_key(e["source_weights"])
            weight_keys.setdefault(wk, e["source_weights"])

    print(
        f"roots: {len(roots)} | eligible tracks: {len(infos)} (of {n_mp3s} mp3s) | "
        f"sets: {len(set_names)} | weight variants: {len(weight_keys)}",
        flush=True,
    )

    # Gather each unique weight matrix once and cache its path index.
    gathered: dict[tuple[tuple[str, float], ...], dict[str, Any]] = {}
    for wk, weights in weight_keys.items():
        paths, mat, comp_config = _gather_matrix(weights, infos, feature_cache)
        fp = dataset_fingerprint(paths, mat, comp_config)
        gathered[wk] = {
            "paths": paths,
            "mat": mat,
            "comp_config": comp_config,
            "fingerprint": fp,
            "index": {p: i for i, p in enumerate(paths)},
        }
        print(f"[reference] weights={dict(weights)} tracks={len(paths)} fp={fp[:12]}", flush=True)

    # PCA reference cache keyed by (weights, exact artifact path order).
    pca_cache: dict[tuple[Any, str], tuple[np.ndarray, bool]] = {}
    canonical_wk = _weight_key(dict(FROZEN_SOURCE_WEIGHTS))
    out_sets: dict[str, Any] = {}
    for name in set_names:
        set_dir, manifest, entries = loaded[name]
        print(f"\n[set] {name} ({len(entries)} maps)", flush=True)
        recipes_out: dict[str, Any] = {}
        for e in entries:
            rid = e["id"]
            wk = _weight_key(e["source_weights"])
            ref = gathered[wk]
            missing = [p for p in e["paths"] if p not in ref["index"]]
            if missing:
                recipes_out[rid] = {
                    "status": "error",
                    "reason": f"{len(missing)} track path(s) missing from current cache",
                }
                print(f"  {rid:<40} SKIP ({len(missing)} missing paths)", flush=True)
                continue
            pk = _paths_key(e["paths"])
            cache_key = (wk, pk)
            if cache_key not in pca_cache:
                idx = np.asarray([ref["index"][p] for p in e["paths"]], dtype=np.int64)
                sub = ref["mat"][idx]
                high = pca_reduce(sub, 50, args.seed)[0]
                sub_fp = dataset_fingerprint(e["paths"], sub, ref["comp_config"])
                pca_cache[cache_key] = (high, sub_fp)
            else:
                high, sub_fp = pca_cache[cache_key]
            scores = score_map(high, e["coords"], seed=args.seed)
            artifact = e["artifact"]
            recipes_out[rid] = {
                "status": "complete",
                "tracks": len(e["paths"]),
                "dims": int(artifact.get("dims", 2)),
                "group": artifact.get("group", rid),
                "source_weights": e["source_weights"],
                "archived_dataset_fingerprint": artifact.get("dataset_fingerprint"),
                "archived_input_fingerprint": artifact.get("input_fingerprint"),
                "reference_fingerprint": sub_fp,
                "scores": scores,
            }
            print(
                f"  {rid:<40} f10={scores['fidelity']:.4f} "
                f"f100={scores['fidelity100']:.4f} "
                f"rho={scores['broad_distance_spearman']} "
                f"trust={scores['trustworthiness']:.4f} "
                f"collapse={scores['near_duplicate_collapse']['collapsed_track_share']:.4f}",
                flush=True,
            )
        archived_fp = manifest.get("dataset_fingerprint")
        canonical_ref = gathered.get(canonical_wk)
        out_sets[name] = {
            "directory": set_dir,
            "archived_dataset_fingerprint": archived_fp,
            "current_canonical_reference_fingerprint": (
                canonical_ref["fingerprint"] if canonical_ref else None
            ),
            "current_canonical_reference_tracks": (
                len(canonical_ref["paths"]) if canonical_ref else None
            ),
            "dataset_fingerprint_matches_current_cache": bool(
                canonical_ref and archived_fp == canonical_ref["fingerprint"]
            ),
            "recipes": recipes_out,
        }

    envelope = {
        "tool": "layout-artifact-fidelity",
        "schema_version": 1,
        "seed": args.seed,
        "score_config": dict(SCORE_CONFIG),
        "pair_seed": args.seed + 1000,
        "reference_note": (
            "Maps are read from existing artifacts; only the high-dimensional "
            "PCA50 reference is re-gathered from the current cache. Artifacts do "
            "not store their original high-dimensional matrix, so if the cache "
            "changed after generation the archived fingerprint differs from the "
            "current reference (recorded per set)."
        ),
        "backend": _backend_info(),
        "sets": out_sets,
    }
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    _atomic_write_json(output, envelope)
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
