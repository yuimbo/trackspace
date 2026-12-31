#!/usr/bin/env python3
"""Reproducible hierarchical-layout prototype benchmark and HTML report.

Compares the production flat multilevel t-SNE path with a plain matched-budget
t-SNE, a single landmark level with weighted interpolation, and the k-means
tree prototype (jitter vs affinity-guided expansion). It gathers the exact
production projection input (``prepare_projection_input`` with centroids), uses
PCA50, and writes a JSON artifact plus an optional self-contained HTML report
with side-by-side query neighborhoods.

Usage::

    python -m backend.benchmark_hierarchical_layout \
        --limit 7153 --output data/layout-evaluation/hierarchy-tree-benchmark.json \
        --html-output data/layout-evaluation/hierarchy-tree-report.html
"""

from __future__ import annotations

import argparse
import os
import time
from collections import OrderedDict
from typing import Any

import numpy as np

from backend.cache import TrackCache
from backend.embeddings import allmusiccaps as clap
from backend.embeddings.feature_cache import (
    LIBRARY_MEMORY_BYTES,
    LIBRARY_MEMORY_ENTRIES,
    FeatureCache,
)
from backend.embeddings.hierarchical_layout import (
    DEFAULT_BRANCHING,
    DEFAULT_COARSE_ITERS,
    DEFAULT_FINAL_ITERS,
    DEFAULT_KNN,
    DEFAULT_LEAF_SIZE,
    DEFAULT_LEVEL_ITERS,
    DEFAULT_TOP_K,
    build_kmeans_tree,
    interpolate_landmark_coords,
    layout_hierarchical,
    _fit_embedding,
)
from backend.embeddings.layout_evaluation import (
    _atomic_write_json,
    _backend_info,
    normalise_aspect,
)
from backend.embeddings.layout_fidelity import boundary_recall, neighbourhood_recall
from backend.embeddings.projection_backends import _fit_tsne
from backend.embeddings.projection_config import (
    MAIN_TSNE_PERPLEXITY_CAP,
    MAIN_TSNE_PERPLEXITY_FLOOR,
)
from backend.benchmark_layout_scaling import broad_distance_spearman
from backend.benchmark_production_projection import (
    _env,
    _roots_summary,
    prepare_inputs,
)
from backend.precompute_layout_evaluation import _data_dir, load_infos
from backend.services.projection_request import projection_params_for_recipe
from backend.services.roots_registry import load_roots_state

FIT_SEED = 42
VARIANTS = (
    "flat_current",
    "flat_plain",
    "landmark",
    "hierarchy_jitter",
    "hierarchy_guided",
)


def _plain_tsne(
    reduced: np.ndarray,
    *,
    iters: tuple[int, int] = DEFAULT_FINAL_ITERS,
    seed: int = FIT_SEED,
    n_jobs: int = -1,
) -> np.ndarray:
    n = len(reduced)
    return _fit_embedding(
        reduced,
        None,
        n_iter=iters[0],
        early_iter=iters[1],
        dims=2,
        seed=seed,
        n_jobs=n_jobs,
        perplexity=min(
            MAIN_TSNE_PERPLEXITY_CAP,
            max(MAIN_TSNE_PERPLEXITY_FLOOR, (n - 1) / 3.0),
        ),
        late_exaggeration=1.25,
    )


def _landmark_fit(
    reduced: np.ndarray,
    *,
    sample_n: int = 1000,
    coarse_iters: tuple[int, int] = DEFAULT_COARSE_ITERS,
    final_iters: tuple[int, int] = DEFAULT_FINAL_ITERS,
    seed: int = FIT_SEED,
    n_jobs: int = -1,
) -> tuple[np.ndarray, dict[str, float]]:
    n = len(reduced)
    k = min(int(sample_n), n)
    timings: dict[str, float] = {}
    if k >= n:
        t0 = time.perf_counter()
        coords = _plain_tsne(reduced, iters=final_iters, seed=seed, n_jobs=n_jobs)
        timings["tsne_final"] = time.perf_counter() - t0
        timings["total"] = timings["tsne_final"]
        return coords, timings
    idx = np.sort(
        np.random.default_rng(seed).choice(n, size=k, replace=False)
    )
    t0 = time.perf_counter()
    coarse = _fit_embedding(
        reduced[idx],
        None,
        n_iter=coarse_iters[0],
        early_iter=coarse_iters[1],
        dims=2,
        seed=seed,
        n_jobs=n_jobs,
        perplexity=min(
            MAIN_TSNE_PERPLEXITY_CAP,
            max(MAIN_TSNE_PERPLEXITY_FLOOR, (len(idx) - 1) / 3.0),
        ),
        late_exaggeration=None,
    )
    timings["coarse"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    init = interpolate_landmark_coords(
        reduced, idx, coarse, k=4, n_jobs=n_jobs
    )
    timings["expand"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    coords = _fit_embedding(
        reduced,
        init,
        n_iter=final_iters[0],
        early_iter=final_iters[1],
        dims=2,
        seed=seed,
        n_jobs=n_jobs,
        perplexity=min(
            MAIN_TSNE_PERPLEXITY_CAP,
            max(MAIN_TSNE_PERPLEXITY_FLOOR, (n - 1) / 3.0),
        ),
        late_exaggeration=1.25,
    )
    timings["tsne_final"] = time.perf_counter() - t0
    timings["total"] = sum(timings.values())
    return coords, timings


def _hierarchy_fit(
    reduced: np.ndarray,
    *,
    guidance: bool,
    seed: int = FIT_SEED,
    n_jobs: int = -1,
) -> tuple[np.ndarray, dict[str, float]]:
    res = layout_hierarchical(
        reduced,
        guidance=guidance,
        top_k=DEFAULT_TOP_K,
        branching=DEFAULT_BRANCHING,
        leaf_size=DEFAULT_LEAF_SIZE,
        coarse_iters=DEFAULT_COARSE_ITERS,
        level_iters=DEFAULT_LEVEL_ITERS,
        final_iters=DEFAULT_FINAL_ITERS,
        final_exaggeration=1.25,
        alpha=0.8,
        beta=0.15,
        knn_k=DEFAULT_KNN,
        seed=seed,
        n_jobs=n_jobs,
    )
    return res.coords, dict(res.timings)


def _metrics(
    reduced: np.ndarray,
    coords: np.ndarray,
    groups: np.ndarray | None,
    *,
    seed: int = FIT_SEED,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "neighbourhood_recall@10": neighbourhood_recall(
            reduced, coords, k=10, sample=512, seed=seed
        ),
        "neighbourhood_recall@30": neighbourhood_recall(
            reduced, coords, k=30, sample=512, seed=seed
        ),
        "neighbourhood_recall@100": neighbourhood_recall(
            reduced, coords, k=100, sample=512, seed=seed
        ),
        "broad_distance_spearman": broad_distance_spearman(
            reduced, coords, n_pairs=8192, seed=seed
        ),
    }
    if groups is not None:
        b10 = boundary_recall(reduced, coords, groups, k=10, sample=512, seed=seed)
        b30 = boundary_recall(reduced, coords, groups, k=30, sample=256, seed=seed)
        out["boundary@10"] = b10
        out["boundary@30"] = b30
    try:
        from sklearn.manifold import trustworthiness

        rng = np.random.default_rng(seed)
        sub = np.sort(rng.choice(len(reduced), min(512, len(reduced)), replace=False))
        out["trustworthiness_subset"] = float(
            trustworthiness(
                reduced[sub], coords[sub], n_neighbors=10, metric="euclidean"
            )
        )
    except Exception:
        pass
    return out


def _run_variant(
    name: str,
    reduced: np.ndarray,
    *,
    recipe_iters: tuple[int, int],
    seed: int,
    n_jobs: int,
) -> tuple[np.ndarray, dict[str, float]]:
    if name == "flat_current":
        stage: dict[str, float] = {}

        def _on_timings(payload: dict[str, float]) -> None:
            stage.update(payload)

        t0 = time.perf_counter()
        _emb, coords = _fit_tsne(
            reduced,
            dims=2,
            tsne_n_iter=recipe_iters[0],
            tsne_early_exaggeration_iter=recipe_iters[1],
            n_jobs=n_jobs,
            on_timings=_on_timings,
        )
        stage["total"] = time.perf_counter() - t0
        return np.asarray(coords, dtype=np.float32), stage
    if name == "flat_plain":
        t0 = time.perf_counter()
        coords = _plain_tsne(
            reduced, iters=DEFAULT_FINAL_ITERS, seed=seed, n_jobs=n_jobs
        )
        dt = time.perf_counter() - t0
        return coords, {"tsne_final": dt, "total": dt}
    if name == "landmark":
        return _landmark_fit(
            reduced,
            sample_n=1000,
            coarse_iters=DEFAULT_COARSE_ITERS,
            final_iters=DEFAULT_FINAL_ITERS,
            seed=seed,
            n_jobs=n_jobs,
        )
    if name == "hierarchy_jitter":
        return _hierarchy_fit(
            reduced, guidance=False, seed=seed, n_jobs=n_jobs
        )
    if name == "hierarchy_guided":
        return _hierarchy_fit(
            reduced, guidance=True, seed=seed, n_jobs=n_jobs
        )
    raise ValueError(f"unknown variant {name!r}")


# ── HTML report ──────────────────────────────────────────────────────────────


def _svg_escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _neighbor_panel_svg(
    coords: np.ndarray,
    query: int,
    native_neighbors: np.ndarray,
    map_neighbors: np.ndarray,
    *,
    seed: int,
) -> tuple[str, int]:
    selected = np.unique(
        np.concatenate([[query], native_neighbors, map_neighbors])
    )
    pts = np.asarray(coords[selected], dtype=np.float64)
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    lo -= span * 0.18
    hi += span * 0.18
    inside = np.flatnonzero(
        (coords[:, 0] >= lo[0])
        & (coords[:, 0] <= hi[0])
        & (coords[:, 1] >= lo[1])
        & (coords[:, 1] <= hi[1])
    )
    if len(inside) > 600:
        rng = np.random.default_rng(seed)
        inside = rng.choice(inside, 600, replace=False)
    width = height = 220
    pad = 8

    def sx(x: float) -> float:
        return pad + (x - lo[0]) / (hi[0] - lo[0]) * (width - 2 * pad)

    def sy(y: float) -> float:
        return height - pad - (y - lo[1]) / (hi[1] - lo[1]) * (height - 2 * pad)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        '<rect width="100%" height="100%" fill="#0f1115"/>',
    ]
    for i in inside:
        if int(i) in (query, *map_neighbors, *native_neighbors):
            continue
        parts.append(
            f'<circle cx="{sx(coords[i, 0]):.1f}" cy="{sy(coords[i, 1]):.1f}" '
            'r="1.4" fill="#6b7280" opacity="0.35"/>'
        )
    for i in native_neighbors:
        parts.append(
            f'<circle cx="{sx(coords[i, 0]):.1f}" cy="{sy(coords[i, 1]):.1f}" '
            'r="4" fill="none" stroke="#34d399" stroke-width="1.5"/>'
        )
    for i in map_neighbors:
        parts.append(
            f'<circle cx="{sx(coords[i, 0]):.1f}" cy="{sy(coords[i, 1]):.1f}" '
            'r="2.6" fill="#60a5fa"/>'
        )
    parts.append(
        f'<circle cx="{sx(coords[query, 0]):.1f}" cy="{sy(coords[query, 1]):.1f}" '
        'r="5.5" fill="#f87171" stroke="#fff" stroke-width="1"/>'
    )
    parts.append("</svg>")
    overlap = len(set(int(x) for x in native_neighbors) & set(int(x) for x in map_neighbors))
    return "".join(parts), overlap


def write_html_report(
    path: str,
    *,
    size: int,
    reduced: np.ndarray,
    paths: list[str],
    variant_coords: dict[str, np.ndarray],
    variant_metrics: dict[str, dict[str, Any]],
    variant_timings: dict[str, dict[str, float]],
    queries_n: int = 8,
    seed: int = FIT_SEED,
) -> None:
    from sklearn.neighbors import NearestNeighbors

    n = len(reduced)
    k = 10
    nn_hi = NearestNeighbors(n_neighbors=min(k + 1, n)).fit(reduced)
    native = nn_hi.kneighbors(reduced, return_distance=False)[:, 1:]
    nn_lo = {
        name: NearestNeighbors(n_neighbors=min(k + 1, n)).fit(coords)
        for name, coords in variant_coords.items()
    }
    map_nn = {
        name: nn_lo[name].kneighbors(coords, return_distance=False)[:, 1:]
        for name, coords in variant_coords.items()
    }
    rng = np.random.default_rng(seed)
    # Prefer queries that have neighbours across the top-level partition when a
    # tree is available; otherwise use a seeded sample.
    query_idx = np.sort(rng.choice(n, min(queries_n, n), replace=False))

    out: list[str] = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>Trackspace hierarchical layout comparison</title>",
        "<style>body{font-family:system-ui,sans-serif;background:#0b0d11;color:#e5e7eb;margin:24px}",
        "table{border-collapse:collapse;margin:16px 0}td,th{border:1px solid #374151;padding:6px 10px;text-align:right}",
        "th:first-child,td:first-child{text-align:left}.query{border-top:1px solid #374151;padding:18px 0}",
        ".panels{display:flex;gap:12px;flex-wrap:wrap}.panel{background:#151922;padding:8px;border-radius:6px}",
        ".panel h4{margin:0 0 6px;font-size:12px;font-weight:600}.small{color:#9ca3af;font-size:12px}",
        ".legend span{margin-right:14px}</style></head><body>",
        f"<h1>Hierarchical layout comparison — {size} tracks</h1>",
        "<p class='legend'><span style='color:#f87171'>● query</span>"
        "<span style='color:#34d399'>○ native top-10</span>"
        "<span style='color:#60a5fa'>● map top-10</span>"
        "<span class='small'>background: nearest local context (sampled if dense)</span></p>",
        "<table><tr><th>variant</th><th>fit s</th><th>recall@10</th><th>recall@30</th>"
        "<th>recall@100</th><th>broad Spearman</th><th>cross-boundary recall@10</th></tr>",
    ]
    for name in variant_coords:
        m = variant_metrics.get(name, {})
        b = m.get("boundary@10", {})
        out.append(
            "<tr>"
            f"<td>{_svg_escape(name)}</td>"
            f"<td>{variant_timings.get(name, {}).get('total', 0.0):.3f}</td>"
            f"<td>{m.get('neighbourhood_recall@10', 0.0):.4f}</td>"
            f"<td>{m.get('neighbourhood_recall@30', 0.0):.4f}</td>"
            f"<td>{m.get('neighbourhood_recall@100', 0.0):.4f}</td>"
            f"<td>{m.get('broad_distance_spearman', 0.0):.4f}</td>"
            f"<td>{b.get('cross_recall', 0.0):.4f}</td>"
            "</tr>"
        )
    out.append("</table>")
    for q in query_idx:
        q = int(q)
        out.append(
            f"<div class='query'><h3>Query {q}: "
            f"{_svg_escape(os.path.basename(paths[q]))}</h3>"
            "<div class='panels'>"
        )
        for name in variant_coords:
            svg, overlap = _neighbor_panel_svg(
                variant_coords[name],
                q,
                native[q],
                map_nn[name][q],
                seed=seed + q,
            )
            out.append(
                "<div class='panel'>"
                f"<h4>{_svg_escape(name)} · overlap {overlap}/{k}</h4>"
                f"{svg}</div>"
            )
        out.append("</div>")
        out.append("<div class='small'>native: ")
        out.append(
            " · ".join(_svg_escape(os.path.basename(paths[i])) for i in native[q])
        )
        out.append("</div></div>")
    out.append("</body></html>")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("".join(out))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark hierarchical k-means layout against flat/landmark baselines."
    )
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--html-output", default=None)
    parser.add_argument("--scope", default="all", choices=("all", "library"))
    parser.add_argument("--recipe", default="default", choices=("default", "genre_full"))
    parser.add_argument("--sizes", default=None, help="Comma-separated nested track counts")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=FIT_SEED)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--queries", type=int, default=8)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise SystemExit(f"unknown variant(s): {', '.join(unknown)}")
    if args.repeats < 1:
        raise SystemExit("--repeats must be >= 1")

    data_dir = os.path.abspath(args.data_dir or _data_dir())
    output = os.path.abspath(
        args.output
        or os.path.join(data_dir, "layout-evaluation", "hierarchy-tree-benchmark.json")
    )
    html_output = os.path.abspath(args.html_output) if args.html_output else None
    roots: OrderedDict[str, str] = OrderedDict()
    root_roles: OrderedDict[str, str] = OrderedDict()
    state_path = os.path.join(data_dir, "roots.json")
    if not os.path.exists(state_path):
        raise SystemExit(f"no roots.json at {state_path}")
    load_roots_state(roots, state_path, default_root=None, root_roles=root_roles)
    if not roots:
        raise SystemExit("no library roots configured")

    params = projection_params_for_recipe(args.recipe, genre_full_enabled=True)
    recipe_iters = (int(params.tsne_n_iter), int(params.tsne_early_exaggeration_iter))
    track_cache = TrackCache(os.path.join(data_dir, "track_cache.db"))
    feature_cache = FeatureCache(
        os.path.join(data_dir, "audio_features.db"),
        max_memory=LIBRARY_MEMORY_ENTRIES,
        max_memory_bytes=LIBRARY_MEMORY_BYTES,
    )
    try:
        infos, n_mp3s = load_infos(roots, track_cache, root_roles, scope=args.scope)
        if not infos:
            raise SystemExit("no cached track fingerprints found")
        if args.limit is not None:
            if args.limit < 2:
                raise SystemExit("--limit must be >= 2")
            if args.limit < len(infos):
                idx = np.sort(
                    np.random.default_rng(args.seed).permutation(len(infos))[
                        : args.limit
                    ]
                )
                infos = [infos[int(i)] for i in idx]
        sizes = (
            [int(s) for s in args.sizes.split(",") if s.strip()]
            if args.sizes
            else [len(infos)]
        )
        # Nested seeded prefixes, matching the production benchmark convention.
        rng = np.random.default_rng(args.seed)
        order = rng.permutation(len(infos))
        subsets = {
            sz: [infos[int(i)] for i in np.sort(order[: min(sz, len(infos))])]
            for sz in sizes
        }
        if args.recipe == "default" and not clap.is_model_ready():
            clap.load_model()

        envelope: dict[str, Any] = {
            "tool": "hierarchical-layout-benchmark",
            "schema_version": 1,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "scope": args.scope,
            "recipe": args.recipe,
            "settings": {
                "seed": args.seed,
                "repeats": args.repeats,
                "variants": variants,
                "requested_sizes": sizes,
                "final_iters": list(DEFAULT_FINAL_ITERS),
                "hierarchy": {
                    "top_k": DEFAULT_TOP_K,
                    "branching": DEFAULT_BRANCHING,
                    "leaf_size": DEFAULT_LEAF_SIZE,
                    "coarse_iters": list(DEFAULT_COARSE_ITERS),
                    "level_iters": list(DEFAULT_LEVEL_ITERS),
                    "knn_k": DEFAULT_KNN,
                    "alpha": 0.8,
                    "beta": 0.15,
                },
            },
            "environment": {**_env(), "backend": _backend_info()},
            "dataset": {
                "fingerprinted_tracks": len(infos),
                "n_mp3s": n_mp3s,
                "roots": _roots_summary(roots, root_roles),
            },
            "results": {},
            "status": "in_progress",
        }
        os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
        _atomic_write_json(output, envelope)

        last_report: dict[str, Any] | None = None
        for requested in sizes:
            subset_infos = subsets[requested]
            emit = lambda stage, info: print(  # noqa: E731
                f"[hier-bench] requested={requested} {stage} "
                + " ".join(f"{k}={v}" for k, v in info.items()),
                flush=True,
            )
            inputs, meta = prepare_inputs(
                subset_infos,
                feature_cache,
                params,
                {"centroids"},
                on_progress=emit,
            )
            inp = inputs["centroids"]
            reduced = np.asarray(inp.reduced, dtype=np.float32)
            paths = list(inp.paths)
            n = len(paths)
            # Fixed reference partition for boundary/seam metrics.
            t_tree = time.perf_counter()
            ref_tree = build_kmeans_tree(
                reduced,
                top_k=DEFAULT_TOP_K,
                branching=DEFAULT_BRANCHING,
                leaf_size=DEFAULT_LEAF_SIZE,
                seed=args.seed,
            )
            ref_tree_s = time.perf_counter() - t_tree
            groups = ref_tree.top_of_point
            size_out: dict[str, Any] = {
                "selected_tracks": n,
                "input": meta,
                "reference_partition_build_s": ref_tree_s,
                "variants": {},
            }
            print(
                f"[hier-bench] n={n} pca={float(getattr(inp, 'pca_s', 0.0)):.3f}s "
                f"reference_tree={ref_tree_s:.3f}s",
                flush=True,
            )
            coords_for_report: dict[str, np.ndarray] = {}
            metrics_for_report: dict[str, dict[str, Any]] = {}
            timings_for_report: dict[str, dict[str, float]] = {}
            for name in variants:
                # Warmup once per variant unless disabled; excluded from timings.
                if not args.no_warmup:
                    _run_variant(
                        name,
                        reduced,
                        recipe_iters=recipe_iters,
                        seed=args.seed,
                        n_jobs=-1,
                    )
                times: list[float] = []
                first = None
                first_timings: dict[str, float] = {}
                for r in range(args.repeats):
                    coords, timings = _run_variant(
                        name,
                        reduced,
                        recipe_iters=recipe_iters,
                        seed=args.seed,
                        n_jobs=-1,
                    )
                    times.append(float(timings.get("total", 0.0)))
                    if first is None:
                        first = coords
                        first_timings = dict(timings)
                    print(
                        f"[hier-bench] n={n} variant={name} round={r} "
                        f"t={times[-1]:.3f}s",
                        flush=True,
                    )
                assert first is not None
                metrics = _metrics(reduced, first, groups, seed=args.seed)
                size_out["variants"][name] = {
                    "timings": first_timings,
                    "seconds": times,
                    "median_seconds": float(np.median(times)),
                    "min_seconds": float(np.min(times)),
                    "max_seconds": float(np.max(times)),
                    "metrics": metrics,
                }
                coords_for_report[name] = first
                metrics_for_report[name] = metrics
                timings_for_report[name] = first_timings
                envelope["results"][str(n)] = size_out
                _atomic_write_json(output, envelope)

            if requested == sizes[-1]:
                last_report = {
                    "size": n,
                    "reduced": reduced,
                    "paths": paths,
                    "coords": coords_for_report,
                    "metrics": metrics_for_report,
                    "timings": timings_for_report,
                }

        if html_output and last_report is not None:
            norm_coords = {
                name: normalise_aspect(coords)
                for name, coords in last_report["coords"].items()
            }
            write_html_report(
                html_output,
                size=int(last_report["size"]),
                reduced=last_report["reduced"],
                paths=last_report["paths"],
                variant_coords=norm_coords,
                variant_metrics=last_report["metrics"],
                variant_timings=last_report["timings"],
                queries_n=args.queries,
                seed=args.seed,
            )
            print(f"report: {html_output}", flush=True)

        envelope["status"] = "complete"
        _atomic_write_json(output, envelope)
        print(f"wrote {output}", flush=True)
    finally:
        pass


if __name__ == "__main__":
    main()
