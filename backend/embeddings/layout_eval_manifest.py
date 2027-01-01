"""Layout-evaluation manifest IO: identity hashes, atomic writes, reader checks."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import fields
from typing import Any

import numpy as np

from .layout_eval_recipes import Recipe

#: Schema version of the manifest and per-recipe artifacts. Bump on a breaking
#: shape change so a reader can reject an old generation explicitly.
SCHEMA_VERSION = 1


# ── identity hashes ───────────────────────────────────────────────────────────


def dataset_fingerprint(paths: list[str], mat: np.ndarray, comp_config: str) -> str:
    """Stable identity of one generation: input vectors + paths + params + versions.

    ``comp_config`` already folds in the source versions token and the full
    vector config (sources, mask, blend, weights), so hashing it plus the ordered
    paths and the matrix bytes makes the fingerprint change whenever any input
    changes and stay stable otherwise. The paths must arrive in the same row
    order as ``mat`` — the caller sorts before gathering, and this function never
    sorts them itself, because the digest must track the actual row order.
    """
    h = hashlib.sha256()
    h.update(comp_config.encode("utf-8"))
    for p in paths:
        h.update(p.encode("utf-8", "replace"))
        h.update(b"\0")
    h.update(np.ascontiguousarray(mat, dtype=np.float32).tobytes())
    return h.hexdigest()


def recipe_revision(
    dataset_fp: str,
    recipe: Recipe,
    *,
    seed: int = 42,
    n_jobs: int = -1,
    versions: dict[str, Any] | None = None,
) -> str:
    """Per-recipe identity: dataset fingerprint + recipe params + effective environment.

    The dataset fingerprint captures the *input* (paths, vectors, vector config);
    it deliberately stays unrelated to the environment. But the fitted map also
    depends on the seed, the embedding-source / projection-library versions, and
    the worker count — approximate-neighbour stages (UMAP) can vary with it — so
    those are folded in here too: a seed, thread-count, or library change must
    produce a different revision even when the input is identical.
    """
    h = hashlib.sha256(dataset_fp.encode("utf-8"))
    h.update(f"seed={seed}".encode("utf-8"))
    h.update(b"\0")
    h.update(f"n_jobs={n_jobs}".encode("utf-8"))
    h.update(b"\0")
    if versions:
        for k in sorted(versions):
            h.update(k.encode("utf-8"))
            h.update(repr(versions[k]).encode("utf-8"))
            h.update(b"\0")
    for f in fields(recipe):
        value = getattr(recipe, f.name)
        if value is None:
            # Optional fields at their ``None`` default are not part of the
            # identity, so the pre-existing recipes keep their exact revisions.
            continue
        h.update(f.name.encode("utf-8"))
        h.update(repr(value).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def _source_versions(feature_cache) -> dict[str, int]:
    from .allmusiccaps import EMBEDDING_VERSION
    from .librosa_audio_features import FEATURES_VERSION
    from .maest import MAEST_VERSION
    from .rhythm_features import RHYTHM_VERSION
    from .supervised import cache_version

    return {
        "clap": EMBEDDING_VERSION,
        "features": FEATURES_VERSION,
        "maest": MAEST_VERSION,
        "rhythm": RHYTHM_VERSION,
        "supervised": cache_version(feature_cache),
    }


def _backend_info() -> dict[str, str]:
    import importlib
    import platform

    info: dict[str, str] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    for key, module_name in (
        ("sklearn", "sklearn"),
        ("openTSNE", "openTSNE"),
        ("umap", "umap"),
    ):
        try:
            info[key] = importlib.import_module(module_name).__version__
        except Exception:
            pass
    return info


# ── atomic writes ─────────────────────────────────────────────────────────────


def _atomic_write_json(path: str, obj: Any) -> None:
    """Write *obj* atomically; refuse non-finite floats rather than emit NaN."""
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        # A failed write must not leave a partial temp file behind.
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


# ── generation ────────────────────────────────────────────────────────────────


def build_manifest(
    *,
    status: str,
    dataset_fingerprint: str,
    count: int,
    sources: tuple[str, ...],
    source_weights: dict[str, float],
    required_sources: tuple[str, ...],
    feature_mask: np.ndarray,
    features_blend: float,
    seed: int,
    n_jobs: int | None,
    reference_id: str,
    reference_ids: dict[int, str],
    backend: dict[str, str],
    versions: dict[str, int],
    recipes: dict[str, dict],
    timings: dict[str, float],
    notes: dict[str, str] | None = None,
) -> dict:
    """Assemble the generation manifest dict (the caller writes it atomically).

    ``backend`` / ``versions`` are the already-computed environment snapshots
    (projection-library versions vs. embedding-source versions); ``recipes`` is
    the per-recipe result dict keyed by id, in fit order. ``reference_id`` stays
    the gallery's 2-D reference; ``reference_ids`` records the per-dimension
    reference actually used (``{2: …, 3: …}``). ``timings`` is the caller's
    measured breakdown (a shared gather/PCA plus per-artifact fits and
    alignments), never a fabricated per-artifact sum.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "dataset_fingerprint": dataset_fingerprint,
        "dataset": {"count": count, "fingerprint": dataset_fingerprint},
        "sources": list(sources),
        "source_weights": {k: float(v) for k, v in source_weights.items()},
        "required_sources": list(required_sources),
        "feature_mask": [int(x) for x in feature_mask],
        "features_blend": float(features_blend),
        "seed": seed,
        **({"n_jobs": int(n_jobs)} if n_jobs is not None else {}),
        "reference_id": reference_id,
        "reference_ids": {str(dim): rid for dim, rid in reference_ids.items()},
        "backend": backend,
        "versions": versions,
        "notes": dict(notes or {}),
        "recipes": {
            rid: {
                "status": r["status"],
                **({"reason": r.get("reason")} if r.get("reason") else {}),
                **(
                    {
                        "label": r["label"],
                        "file": f"{rid}.json",
                        "revision": r["revision"],
                        "tracks": r["tracks"],
                        "timings": r["timings"],
                        "aligned_to": r.get("aligned_to"),
                        "input_fingerprint": r["input_fingerprint"],
                        "source_weights": r["source_weights"],
                        "dims": r["dims"],
                        "group": r["group"],
                    }
                    if r["status"] == "complete"
                    else {}
                ),
            }
            for rid, r in recipes.items()
        },
        "timings": dict(timings),
        "created_at": _iso_now(),
    }


def manifest_dict(output_dir: str) -> dict | None:
    """Read the current manifest, or ``None`` when it does not exist or is malformed."""
    path = os.path.join(output_dir, "manifest.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def load_completed(output_dir: str) -> dict[str, dict]:
    """Completed recipes of the current manifest, whatever its overall status.

    A long generation writes the manifest ``in_progress`` while each recipe's
    artifact lands, so the gallery can already show the finished maps of the
    current run. The manifest file is replaced atomically, so it always belongs
    to the current generation; staleness is guarded per-recipe by the
    fingerprint/revision check in :func:`load_recipe_json`. An unfinished recipe
    (anything not ``complete``) is excluded.
    """
    manifest = manifest_dict(output_dir)
    if not manifest:
        return {}
    recipes = manifest.get("recipes") or {}
    return {
        rid: r
        for rid, r in recipes.items()
        if isinstance(r, dict) and r.get("status") == "complete"
    }


def load_recipe_json(output_dir: str, recipe_id: str) -> dict | None:
    """Read and validate one completed recipe artifact, or ``None``.

    The current manifest may be ``in_progress``/``partial``/``failed`` during a
    long generation: a completed recipe of that same run is still served, but
    only when its dataset fingerprint *and* revision match the manifest's, so a
    stale file from a previous dataset or environment can never be served. A
    recipe the manifest does not mark ``complete`` is rejected.
    """
    manifest = manifest_dict(output_dir)
    if not manifest:
        return None
    recipes = manifest.get("recipes") or {}
    entry = recipes.get(recipe_id)
    if not isinstance(entry, dict) or entry.get("status") != "complete":
        return None
    expected_fp = manifest.get("dataset_fingerprint")
    expected_rev = entry.get("revision")
    path = os.path.join(output_dir, f"{recipe_id}.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("positions"), list):
        return None
    if data.get("id") != recipe_id:
        return None
    if expected_fp and data.get("dataset_fingerprint") != expected_fp:
        return None
    if expected_rev and data.get("revision") != expected_rev:
        return None
    # A source-mix variant records its own actual input fingerprint (distinct
    # from the gallery dataset fingerprint). When the manifest entry records one,
    # the artifact must match it; a manifest/artifact pair from before this field
    # existed (neither records it) still passes the older checks above.
    expected_input_fp = entry.get("input_fingerprint")
    if expected_input_fp and data.get("input_fingerprint") != expected_input_fp:
        return None
    expected_dims = entry.get("dims", 2)
    data_dims = data.get("dims", 2)
    if expected_dims not in (2, 3) or data_dims != expected_dims:
        return None
    # The paired-family id must match too (defaulting to the recipe id on older
    # artifacts), so a 2-D artifact cannot masquerade as its 3-D sibling's group.
    expected_group = entry.get("group", recipe_id)
    if data.get("group", recipe_id) != expected_group:
        return None
    positions = data["positions"]
    for pos in positions:
        if not isinstance(pos, dict):
            return None
        x, y = pos.get("x"), pos.get("y")
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            return None
        if not (np.isfinite(x) and np.isfinite(y)):
            return None
        if data_dims == 3:
            # A 3-D artifact must carry a finite z on every position. 2-D
            # artifacts ignore any legacy extra ``z`` key.
            z = pos.get("z")
            if not isinstance(z, (int, float)) or not np.isfinite(z):
                return None
    return data


def _iso_now() -> str:
    import datetime

    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
