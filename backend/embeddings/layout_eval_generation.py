"""Layout-evaluation generation: fit, align, write artifacts, and manifest."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from .layout_eval_fit import MissingDependencyError
from .layout_eval_manifest import (
    _atomic_write_json,
    _backend_info,
    _source_versions,
    build_manifest,
    dataset_fingerprint,
    manifest_dict,
    recipe_revision,
)
from .layout_eval_recipes import (
    BASELINE_ID,
    MIN_TRACKS,
    RECIPES_BY_ID,
    Recipe,
    recipe_params,
    resolve_recipe_set,
    validate_recipe_sources_for,
)

log = logging.getLogger(__name__)


def _facade():
    """Resolve monkeypatchable public names through the compatibility facade."""
    from . import layout_evaluation

    return layout_evaluation


def _fit_one_recipe(
    *,
    rid: str,
    recipe: Recipe,
    mat: np.ndarray,
    fp: str,
    gather_t: float,
    variants: dict[str, tuple[np.ndarray, str, float] | None],
    paths: list[str],
    n: int,
    ref_id: str,
    ref_state: tuple[list[str], np.ndarray] | None,
    seed: int,
    n_jobs: int,
    env_versions: dict[str, Any],
    source_weights: dict[str, float],
    output_dir: str,
) -> tuple[dict, tuple[list[str], np.ndarray] | None]:
    """Fit, align, normalise and write ONE recipe's artifact.

    Returns ``(manifest entry, updated reference state)``. The reference state is
    ``(ref_paths, ref_coords)`` when *rid* is the reference recipe (the caller
    keeps it for the remaining recipes), else ``None``. Any failure — a missing
    dependency, a non-finite fit or alignment, a write error — records a clean
    per-recipe error entry and the run continues.
    """
    if n < MIN_TRACKS:
        return (
            {
                "status": "skipped",
                "reason": (
                    f"too few tracks ({n} < {MIN_TRACKS}): the t-SNE perplexity "
                    "clamp cannot hold"
                ),
            },
            None,
        )
    if recipe.source_weights is not None:
        if rid not in variants or variants[rid] is None:
            return (
                {
                    "status": "error",
                    "reason": (
                        "variant input path set diverged from the control; "
                        "refusing to fit/align on a different track universe"
                    ),
                },
                None,
            )
        mat_rid, input_fp_rid, gather_rid = variants[rid]
    else:
        mat_rid, input_fp_rid, gather_rid = mat, fp, gather_t

    ref_paths = ref_state[0] if ref_state is not None else None
    ref_coords = ref_state[1] if ref_state is not None else None
    try:
        coords, timings = _facade().fit_recipe(mat_rid, recipe, seed=seed, n_jobs=n_jobs)
        timings["gather"] = gather_rid
        aligned_to: str | None = None
        new_ref: tuple[list[str], np.ndarray] | None = None
        if rid == ref_id:
            new_ref = (list(paths), coords)
            timings["alignment"] = 0.0
        else:
            t0 = time.perf_counter()
            if ref_coords is not None and ref_paths is not None:
                coords = _facade().orthogonal_align_to(coords, paths, ref_coords, ref_paths)
                aligned_to = ref_id
            timings["alignment"] = time.perf_counter() - t0

        normed = _facade().normalise_aspect(coords)
        dims = recipe.dims or 2
        if dims == 3:
            positions = [
                {
                    "path": paths[i],
                    "x": float(normed[i, 0]),
                    "y": float(normed[i, 1]),
                    "z": float(normed[i, 2]),
                }
                for i in range(n)
            ]
        else:
            positions = [
                {"path": paths[i], "x": float(normed[i, 0]), "y": float(normed[i, 1])}
                for i in range(n)
            ]
        timings["total"] = (
            timings.get("pca", 0.0)
            + timings.get("tsne", 0.0)
            + timings.get("umap", 0.0)
            + timings.get("alignment", 0.0)
        )
        # The revision keys on the recipe's *actual* input fingerprint plus its
        # explicit params (including the source mix), so a different mix for the
        # same gallery dataset gets its own revision and rating identity.
        revision = recipe_revision(
            input_fp_rid, recipe, seed=seed, n_jobs=n_jobs, versions=env_versions
        )
        actual_weights = {
            k: float(v)
            for k, v in (
                dict(recipe.source_weights)
                if recipe.source_weights is not None
                else source_weights
            ).items()
        }
        artifact = {
            "id": rid,
            "label": recipe.label,
            "revision": revision,
            "dataset_fingerprint": fp,
            "input_fingerprint": input_fp_rid,
            "source_weights": actual_weights,
            "recipe": recipe_params(recipe),
            "tracks": n,
            "aligned_to": aligned_to,
            "dims": dims,
            "group": recipe.group or rid,
            "timings": timings,
            "positions": positions,
        }
        _atomic_write_json(os.path.join(output_dir, f"{rid}.json"), artifact)
    except MissingDependencyError as e:
        return {"status": "error", "reason": str(e)}, None
    except Exception as e:
        log.exception("recipe %s failed", rid)
        return {"status": "error", "reason": f"{type(e).__name__}: {e}"}, None
    return (
        {
            "status": "complete",
            "label": recipe.label,
            "revision": revision,
            "tracks": n,
            "timings": timings,
            "aligned_to": aligned_to,
            "input_fingerprint": input_fp_rid,
            "source_weights": actual_weights,
            "dims": dims,
            "group": recipe.group or rid,
        },
        new_ref,
    )


def run_generation(
    *,
    feature_cache,
    infos: list[dict],
    output_dir: str,
    sources: tuple[str, ...],
    source_weights: dict[str, float],
    required_sources: tuple[str, ...],
    feature_mask: np.ndarray,
    features_blend: float,
    seed: int = 42,
    n_jobs: int = -1,
    recipe_ids: list[str] | None = None,
    reference_id: str | None = None,
    limit: int | None = None,
    on_progress: Callable | None = None,
) -> dict[str, Any]:
    """Gather once, fit every requested recipe, and write the artifacts.

    Every non-reference map is aligned (orthogonal rotation/reflection only) onto
    the ``reference_id`` recipe, which is fitted first and auto-included if it was
    not already requested. Default reference is :data:`BASELINE_ID`.

    ``on_progress(stage, done, total)`` receives coarse progress (a string stage
    and counts) for the CLI's verbose output.

    Returns the final manifest dict. An empty ``in_progress`` manifest is
    written before the control gather, so a reader can never serve recipes from a
    previous generation while this one is preparing. The final status is
    ``complete`` when every requested recipe completed, ``partial`` when some
    did, and ``failed`` when none did; per-recipe serving rules are unchanged.
    """
    from .layout import prepare_projection_input

    os.makedirs(output_dir, exist_ok=True)

    ref_id = reference_id or BASELINE_ID
    if ref_id not in RECIPES_BY_ID:
        raise ValueError(
            f"unknown reference recipe id: {ref_id!r} "
            f"(choose from {', '.join(RECIPES_BY_ID)})"
        )
    if (RECIPES_BY_ID[ref_id].dims or 2) != 2:
        raise ValueError(
            f"reference recipe {ref_id!r} must be 2-D; 3-D maps align onto their "
            "explicit <reference>_3d sibling"
        )

    chosen = resolve_recipe_set(recipe_ids, ref_id)

    # Cross-dimension runs: the 2-D reference stays the gallery reference, and
    # every 3-D map aligns onto the explicit ``<reference>_3d`` sibling. Only the
    # registered sibling is used (no suffix parser for arbitrary ids); it is
    # auto-included when absent and fitted after the whole 2-D group so each
    # dimension's reference state is independent.
    reference_ids: dict[int, str] = {2: ref_id}
    if any((RECIPES_BY_ID[rid].dims or 2) == 3 for rid in chosen):
        ref_3d = f"{ref_id}_3d"
        if ref_3d not in RECIPES_BY_ID:
            raise ValueError(
                f"3-D recipes requested but reference {ref_id!r} has no "
                f"registered 3-D sibling {ref_3d!r}"
            )
        reference_ids[3] = ref_3d
        chosen_2d = [rid for rid in chosen if (RECIPES_BY_ID[rid].dims or 2) == 2]
        chosen_3d = [rid for rid in chosen if (RECIPES_BY_ID[rid].dims or 2) == 3]
        chosen = (
            chosen_2d
            + [ref_3d]
            + [rid for rid in chosen_3d if rid != ref_3d]
        )

    # A mix recipe declares a complete weight vector; when the run gathers a
    # *subset* of sources, any positive-weight source outside that subset would be
    # silently dropped (only enabled sources contribute). Reject the run before
    # any gather or artifact write rather than record a map that claims a mix it
    # never actually used.
    validate_recipe_sources_for(chosen, sources)

    # Environment that determines each fitted map: the embedding-source versions
    # (a source's cached vectors) and the projection-library versions (the fit
    # primitives). Folded into every recipe's revision so a changed environment
    # invalidates a previous run's artifact even with identical input.
    source_versions = _source_versions(feature_cache)
    backend_info = _backend_info()
    env_versions: dict[str, Any] = {**source_versions, **backend_info}
    notes: dict[str, str] = {}
    if any("umap" in RECIPES_BY_ID[rid].method for rid in chosen):
        notes["umap_jit"] = (
            "UMAP's first call includes a Numba JIT compile, so its "
            "timing on a fresh process is inflated."
        )

    # Invalidate a previous generation's ``complete`` manifest before the
    # expensive gather. Configuration is already validated above, so this write
    # never follows a rejected run; the fingerprint/count/timings are filled in
    # once the control gather has produced them.
    manifest_state: dict[str, Any] = {
        "fingerprint": "",
        "count": 0,
        "gather": 0.0,
        "fit_start": None,
    }

    def _write_manifest(status: str) -> None:
        fit_start = manifest_state["fit_start"]
        manifest = build_manifest(
            status=status,
            dataset_fingerprint=manifest_state["fingerprint"],
            count=manifest_state["count"],
            sources=sources,
            source_weights=source_weights,
            required_sources=required_sources,
            feature_mask=feature_mask,
            features_blend=features_blend,
            seed=seed,
            n_jobs=n_jobs,
            reference_id=ref_id,
            reference_ids=reference_ids,
            backend=backend_info,
            versions=source_versions,
            recipes=results,
            timings={
                "gather": manifest_state["gather"],
                "total": (
                    0.0
                    if fit_start is None
                    else time.perf_counter() - fit_start
                ),
            },
            notes=notes,
        )
        _atomic_write_json(os.path.join(output_dir, "manifest.json"), manifest)

    results: dict[str, dict] = {}
    _write_manifest("in_progress")

    # 1. Control gather with the passed (default) weights → the gallery dataset
    # fingerprint. Every recipe without its own ``source_weights`` fits this
    # matrix, and the reference (default) map always does, so the artifact
    # ``dataset_fingerprint`` stays the gallery's control fingerprint.
    t_gather = time.perf_counter()
    inp = prepare_projection_input(
        infos,
        feature_cache,
        sources=sources,
        feature_mask=feature_mask,
        features_blend=features_blend,
        source_weights=source_weights,
        required_sources=required_sources,
    )
    gather_t = time.perf_counter() - t_gather

    paths = list(inp.paths)
    mat = inp.mat
    order: list[int] | None = None
    if limit is not None and limit > 0 and len(paths) > limit:
        order = sorted(range(len(paths)), key=lambda i: paths[i])
        order = order[: int(limit)]
        paths = [paths[i] for i in order]
        mat = mat[order]
    n = len(paths)

    comp_config = inp.comp_config
    fp = dataset_fingerprint(paths, mat, comp_config)

    # 2. Variant gathers: each recipe with its own explicit source mix gets its
    # own composite matrix through the same shared production helper, with only
    # the weights overlaid — no other parameter changes. The variant's track
    # universe must match the control's exactly (same paths, same order): a
    # different set would make the maps incomparable and is rejected outright,
    # never silently sliced or faked to the control's center.
    variants: dict[str, tuple[np.ndarray, str, float] | None] = {}
    for rid in chosen:
        recipe = RECIPES_BY_ID[rid]
        if recipe.source_weights is None:
            continue
        t_variant = time.perf_counter()
        inp_v = prepare_projection_input(
            infos,
            feature_cache,
            sources=sources,
            feature_mask=feature_mask,
            features_blend=features_blend,
            source_weights=dict(recipe.source_weights),
            required_sources=required_sources,
        )
        v_gather = time.perf_counter() - t_variant
        v_paths = list(inp_v.paths)
        v_mat = inp_v.mat
        if order is not None and len(v_paths) > limit:
            v_paths = [v_paths[i] for i in order]
            v_mat = v_mat[order]
        if v_paths != paths:
            # Path-set mismatch: reject the variant, no alignment/slicing/fake
            # center. It is recorded as an error in the fit loop below.
            variants[rid] = None
            continue
        v_fp = dataset_fingerprint(v_paths, v_mat, inp_v.comp_config)
        variants[rid] = (v_mat, v_fp, v_gather)

    def _progress(stage: str, done: int = 0, total: int = 0) -> None:
        if on_progress is not None:
            on_progress(stage, done, total)

    manifest_state.update(fingerprint=fp, count=n, gather=gather_t)
    manifest_state["fit_start"] = time.perf_counter()
    # Per-dimension reference state: a 3-D map must never align onto the 2-D
    # reference (or vice versa), so each dimension keeps its own paths/coords.
    ref_states: dict[int, tuple[list[str], np.ndarray] | None] = {}

    _write_manifest("in_progress")
    _progress("gather", 0, n)

    for i, rid in enumerate(chosen):
        _progress(rid, i, len(chosen))
        recipe = RECIPES_BY_ID[rid]
        dims = recipe.dims or 2
        entry, new_ref = _fit_one_recipe(
            rid=rid,
            recipe=recipe,
            mat=mat,
            fp=fp,
            gather_t=gather_t,
            variants=variants,
            paths=paths,
            n=n,
            ref_id=reference_ids[dims],
            ref_state=ref_states.get(dims),
            seed=seed,
            n_jobs=n_jobs,
            env_versions=env_versions,
            source_weights=source_weights,
            output_dir=output_dir,
        )
        if new_ref is not None:
            ref_states[dims] = new_ref
        results[rid] = entry
        _write_manifest("in_progress")
        _progress(rid, i + 1, len(chosen))

    complete = sum(1 for entry in results.values() if entry.get("status") == "complete")
    if complete == len(chosen):
        status = "complete"
    elif complete:
        status = "partial"
    else:
        status = "failed"
    _write_manifest(status)
    _progress(status, len(chosen), len(chosen))
    return manifest_dict(output_dir)
