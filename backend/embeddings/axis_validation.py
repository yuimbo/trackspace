"""Offline validation and recalibration for the semantic ``AXES``.

``clap_describe.AXES`` is hand-authored and its mean/std/reliability constants are
fitted on the frozen 499-track / 21-genre evaluation cohort. This module is the
pre-ship gate for axes and the read-only tool for checking whether the live
AllMusicCaps cache has drifted:

* :func:`validate_axes` checks that every axis separates folder genres at
  ``|Cohen's d| >= 0.5`` and, when the cohort split is supplied, that its best
  development-split pair replicates with the same sign on the held-out split.
  Curated :data:`KNOWN_PAIR_CHECKS` also assert the expected directional contrasts
  (Techno vs Ambient leans beat-driven/stimulating/energetic, …). Constant,
  noisy, or sign-flipped axes fail instead of shipping.
* :func:`refit_axes` computes a candidate mean/std (and optionally reliability
  from folder labels) from any aligned pooled embedding matrix.

CLI (offline, read-only SQLite, no import-time model load or cache migration)::

    python -m backend.embeddings.axis_validation --mode validate
    python -m backend.embeddings.axis_validation --mode refit --out /tmp/axes.json

Both modes use the local AllMusicCaps text encoder unless ``--directions`` is
supplied. ``refit`` reads the live cache and prints a candidate reference; it
never mutates the database or production ``AXES`` constants.

Runtime auto-refit is intentionally not wired here. Mean/std feed percentile
readouts, reliability needs folder labels absent from the vector cache, and a
silent change per AllMusicCaps write epoch would move user-visible percentiles;
adopt a refit deliberately after checking drift (see ``TODO.md``).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sqlite3
import sys
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from .clap_describe import AXES, TEMPORAL_POLES, Axis
from .linalg_utils import l2_normalize
from .versions import EMBEDDING_VERSION

#: Minimum |Cohen's d| a validated axis / known folder contrast must reach.
MIN_COHENS_D = 0.5

#: AllMusicCaps pooled embedding size (512 float32 values stored as float16).
POOLED_EMBEDDING_DIM = 512
_POOLED_BLOB_BYTES = POOLED_EMBEDDING_DIM * 2

#: Refuse to print a live-library reference from fewer rows than this.
MIN_REFERENCE_ROWS = 64


@dataclass(frozen=True)
class AxisExpectation:
    """Directional contrast expected for one axis on a known folder pair."""

    #: Positive-pole name (``Axis.pos``).
    axis: str
    #: +1 when ``label_a`` should lean the positive pole, -1 the negative pole.
    sign: int
    min_abs_d: float = MIN_COHENS_D


@dataclass(frozen=True)
class PairCheck:
    """A known folder pair that the axis set must separate."""

    label_a: str
    label_b: str
    expected: tuple[AxisExpectation, ...] = ()
    min_separating_axes: int = 1


#: Curated genre pairs and the axis lean each must preserve. Signs are relative
#: to (label_a - label_b) along the axis positive pole. These are broad folder
#: contrasts, not listening-test ground truth; they catch regressions and junk
#: directions with clear margins.
KNOWN_PAIR_CHECKS: tuple[PairCheck, ...] = (
    PairCheck(
        "Techno",
        "Ambient",
        expected=(
            AxisExpectation("beatless", -1),   # Techno is beat-driven
            AxisExpectation("meditative", -1),  # Techno is stimulating
            AxisExpectation("loungy", -1),      # Techno is energetic
        ),
        min_separating_axes=3,
    ),
    PairCheck(
        "Deep House",
        "Ambient",
        expected=(
            AxisExpectation("beatless", -1),
            AxisExpectation("meditative", -1),
            AxisExpectation("warm", 1),        # Deep House is warmer
        ),
        min_separating_axes=3,
    ),
    PairCheck(
        "Dnb",
        "Ambient",
        expected=(
            AxisExpectation("beatless", -1),
            AxisExpectation("percussive", 1),
            AxisExpectation("drums", 1),
        ),
        min_separating_axes=3,
    ),
    PairCheck(
        "Techno",
        "Downtempo",
        expected=(
            AxisExpectation("beatless", -1),
            AxisExpectation("meditative", -1),
            AxisExpectation("loungy", -1),
            AxisExpectation("restrained", -1),
        ),
        min_separating_axes=4,
    ),
    PairCheck(
        "Dubstep",
        "Ambient",
        expected=(
            AxisExpectation("beatless", -1),
            AxisExpectation("bass-led", 1),
        ),
        min_separating_axes=2,
    ),
    PairCheck(
        "Dub Techno",
        "Ambient",
        expected=(
            AxisExpectation("beatless", -1),
            AxisExpectation("meditative", -1),
        ),
        min_separating_axes=2,
    ),
)


@dataclass(frozen=True)
class AxisValidationResult:
    pos: str
    neg: str
    max_abs_d: float
    best_pair: tuple[str, str] | None
    heldout_d: float | None
    split_replicated: bool | None
    ok: bool
    failures: tuple[str, ...]


@dataclass(frozen=True)
class PairValidationResult:
    label_a: str
    label_b: str
    separating_axes: tuple[str, ...]
    oriented_d: dict[str, float]
    ok: bool
    failures: tuple[str, ...]


@dataclass(frozen=True)
class ValidationReport:
    ok: bool
    min_cohens_d: float
    axis_results: tuple[AxisValidationResult, ...]
    pair_results: tuple[PairValidationResult, ...]
    skipped_pairs: tuple[str, ...]

    @property
    def failures(self) -> tuple[str, ...]:
        out = [
            f"axis {r.pos}<->{r.neg}: {msg}"
            for r in self.axis_results
            for msg in r.failures
        ]
        out.extend(
            f"pair {r.label_a} vs {r.label_b}: {msg}"
            for r in self.pair_results
            for msg in r.failures
        )
        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "min_cohens_d": self.min_cohens_d,
            "failures": list(self.failures),
            "skipped_pairs": list(self.skipped_pairs),
            "axes": [
                {
                    "pos": r.pos,
                    "neg": r.neg,
                    "max_abs_d": round(r.max_abs_d, 4),
                    "best_pair": list(r.best_pair) if r.best_pair else None,
                    "heldout_d": None if r.heldout_d is None else round(r.heldout_d, 4),
                    "split_replicated": r.split_replicated,
                    "ok": r.ok,
                    "failures": list(r.failures),
                }
                for r in self.axis_results
            ],
            "pairs": [
                {
                    "label_a": r.label_a,
                    "label_b": r.label_b,
                    "separating_axes": list(r.separating_axes),
                    "oriented_d": {k: round(v, 4) for k, v in r.oriented_d.items()},
                    "ok": r.ok,
                    "failures": list(r.failures),
                }
                for r in self.pair_results
            ],
        }


def cohens_d(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    """Pooled Cohen's d ``mean(a) - mean(b)``; 0 when either group is too small."""
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    if x.size < 2 or y.size < 2:
        return 0.0
    df = x.size + y.size - 2
    pooled_var = ((x.size - 1) * x.var(ddof=1) + (y.size - 1) * y.var(ddof=1)) / df
    if not math.isfinite(pooled_var) or pooled_var <= 1e-18:
        return 0.0
    return float((x.mean() - y.mean()) / math.sqrt(pooled_var))


def project_vectors(vectors: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Project L2-normalised pooled vectors onto unit axis directions."""
    rows = l2_normalize(np.asarray(vectors, dtype=np.float32))
    dirs = np.asarray(directions, dtype=np.float32)
    if rows.ndim != 2 or dirs.ndim != 2 or rows.shape[1] != dirs.shape[1]:
        raise ValueError(
            f"vector/direction shape mismatch: {rows.shape} vs {dirs.shape}"
        )
    return (rows @ dirs.T).astype(np.float64)


def _label_pairs(labels: np.ndarray) -> list[tuple[str, str]]:
    unique = sorted(set(labels.tolist()))
    return [
        (a, b)
        for i, a in enumerate(unique)
        for b in unique[i + 1 :]
        if int(np.sum(labels == a)) >= 2 and int(np.sum(labels == b)) >= 2
    ]


def _column_d(
    column: np.ndarray, labels: np.ndarray, label_a: str, label_b: str
) -> float:
    return cohens_d(column[labels == label_a], column[labels == label_b])


def _best_pair(
    column: np.ndarray, labels: np.ndarray, pairs: Sequence[tuple[str, str]]
) -> tuple[float, float, tuple[str, str]] | None:
    best: tuple[float, float, tuple[str, str]] | None = None
    for a, b in pairs:
        d = _column_d(column, labels, a, b)
        key = abs(d)
        if best is None or key > best[0]:
            best = (key, d, (a, b))
    return best


def validate_axes(
    projections: np.ndarray,
    labels: Sequence[str] | np.ndarray,
    axes: Sequence[Axis] = AXES,
    *,
    splits: Sequence[str] | np.ndarray | None = None,
    pair_checks: Sequence[PairCheck] = KNOWN_PAIR_CHECKS,
    min_cohens_d: float = MIN_COHENS_D,
) -> ValidationReport:
    """Check that *axes* separate folder genres and known pairs.

    *projections* is ``(n_tracks, n_axes)`` from :func:`project_vectors`. Every
    axis must reach ``max |d| >= min_cohens_d`` across folder pairs. When
    *splits* contains ``"dev"`` and ``"heldout"`` rows, the axis's best dev pair
    must keep the same sign and ``>= min_cohens_d`` on held-out rows, reducing
    false passes from axes that only fit the development split. Each curated
    pair check additionally verifies its expected axis directions and minimum
    number of separating axes.
    """
    axes = tuple(axes)
    proj = np.asarray(projections, dtype=np.float64)
    labs = np.asarray(labels, dtype=str).reshape(-1)
    if proj.ndim != 2 or proj.shape[1] != len(axes) or proj.shape[0] != labs.size:
        raise ValueError(
            "projections must be (n_tracks, n_axes), matching labels and axes"
        )
    split_arr: np.ndarray | None = None
    if splits is not None:
        split_arr = np.asarray(splits, dtype=str).reshape(-1)
        if split_arr.size != labs.size:
            raise ValueError("splits must align with labels")
    has_split = (
        split_arr is not None
        and "dev" in set(split_arr.tolist())
        and "heldout" in set(split_arr.tolist())
    )
    dev_mask = split_arr == "dev" if has_split and split_arr is not None else None
    held_mask = split_arr == "heldout" if has_split and split_arr is not None else None

    all_pairs = _label_pairs(labs)
    dev_pairs = _label_pairs(labs[dev_mask]) if dev_mask is not None else []

    axis_results: list[AxisValidationResult] = []
    for i, axis in enumerate(axes):
        column = proj[:, i]
        failures: list[str] = []
        best = _best_pair(column, labs, all_pairs)
        max_abs = 0.0
        best_pair: tuple[str, str] | None = None
        if best is None:
            failures.append("no folder pair with at least two tracks per label")
        else:
            max_abs, _d, best_pair = best
            if max_abs < min_cohens_d:
                failures.append(
                    f"max |d| {max_abs:.3f} on {best_pair[0]} vs {best_pair[1]} "
                    f"< {min_cohens_d:.2f}"
                )

        heldout_d: float | None = None
        split_replicated: bool | None = None
        if has_split and dev_mask is not None and held_mask is not None:
            dev_best = _best_pair(column[dev_mask], labs[dev_mask], dev_pairs)
            if dev_best is None:
                split_replicated = False
                failures.append("no dev folder pair with at least two tracks")
            else:
                _, dev_d, (a, b) = dev_best
                if (
                    int(np.sum(labs[held_mask] == a)) < 2
                    or int(np.sum(labs[held_mask] == b)) < 2
                ):
                    heldout_d = None
                    split_replicated = False
                    failures.append(
                        f"held-out split lacks two tracks for best dev pair {a} vs {b}"
                    )
                else:
                    heldout_d = _column_d(
                        column[held_mask], labs[held_mask], a, b
                    )
                    sign = 1.0 if dev_d >= 0 else -1.0
                    split_replicated = sign * heldout_d >= min_cohens_d
                    if not split_replicated:
                        failures.append(
                            f"best dev pair {a} vs {b} (d={dev_d:+.3f}) does not "
                            f"replicate on held-out (d={heldout_d:+.3f})"
                        )
        axis_results.append(
            AxisValidationResult(
                pos=axis.pos,
                neg=axis.neg,
                max_abs_d=float(max_abs),
                best_pair=best_pair,
                heldout_d=None if heldout_d is None else float(heldout_d),
                split_replicated=split_replicated,
                ok=not failures,
                failures=tuple(failures),
            )
        )

    by_pos = {axis.pos: i for i, axis in enumerate(axes)}
    pair_results: list[PairValidationResult] = []
    skipped_pairs: list[str] = []
    for check in pair_checks:
        pair_label = f"{check.label_a} vs {check.label_b}"
        if (
            int(np.sum(labs == check.label_a)) < 2
            or int(np.sum(labs == check.label_b)) < 2
        ):
            skipped_pairs.append(pair_label)
            continue
        failures = []
        separating: list[str] = []
        oriented: dict[str, float] = {}
        for i, axis in enumerate(axes):
            d = _column_d(proj[:, i], labs, check.label_a, check.label_b)
            if abs(d) >= min_cohens_d:
                separating.append(axis.pos)
        for expectation in check.expected:
            axis_index = by_pos.get(expectation.axis)
            if axis_index is None:
                failures.append(f"expected axis {expectation.axis!r} missing")
                continue
            signed = _column_d(
                proj[:, axis_index], labs, check.label_a, check.label_b
            )
            oriented[expectation.axis] = signed
            threshold = max(min_cohens_d, expectation.min_abs_d)
            if expectation.sign * signed < threshold:
                want = "positive" if expectation.sign > 0 else "negative"
                failures.append(
                    f"axis {expectation.axis} expected {check.label_a} on {want} "
                    f"pole at |d| >= {threshold:.2f}, got d={signed:+.3f}"
                )
        if len(separating) < check.min_separating_axes:
            failures.append(
                f"only {len(separating)} separating axes at |d| >= "
                f"{min_cohens_d:.2f}, need {check.min_separating_axes}"
            )
        pair_results.append(
            PairValidationResult(
                label_a=check.label_a,
                label_b=check.label_b,
                separating_axes=tuple(separating),
                oriented_d=oriented,
                ok=not failures,
                failures=tuple(failures),
            )
        )

    ok = all(r.ok for r in axis_results) and all(r.ok for r in pair_results)
    return ValidationReport(
        ok=ok,
        min_cohens_d=float(min_cohens_d),
        axis_results=tuple(axis_results),
        pair_results=tuple(pair_results),
        skipped_pairs=tuple(skipped_pairs),
    )


def refit_axes(
    vectors: np.ndarray,
    directions: np.ndarray,
    axes: Sequence[Axis] = AXES,
    *,
    labels: Sequence[str] | np.ndarray | None = None,
) -> tuple[Axis, ...]:
    """Return *axes* with mean/std refitted on *vectors*.

    Mean/std are population moments of the unit-vector projections, matching the
    cohort calibration. When *labels* are supplied, ``reliability`` is recomputed
    as the largest pairwise |Cohen's d| across folders for non-structural axes;
    temporal poles keep their stored reliability because it was measured from
    segment stability rather than pooled projections (see ``research.md``).
    """
    axes = tuple(axes)
    proj = project_vectors(vectors, directions)
    if proj.shape[0] < 2:
        raise ValueError("need at least two vectors to refit axis statistics")
    means = proj.mean(axis=0)
    stds = proj.std(axis=0, ddof=0)
    lab_arr = None if labels is None else np.asarray(labels, dtype=str).reshape(-1)
    if lab_arr is not None and lab_arr.size != proj.shape[0]:
        raise ValueError("labels must align with vectors")
    pairs = _label_pairs(lab_arr) if lab_arr is not None else []
    out: list[Axis] = []
    for i, axis in enumerate(axes):
        reliability = float(axis.reliability)
        if lab_arr is not None and axis.pos not in TEMPORAL_POLES:
            best = _best_pair(proj[:, i], lab_arr, pairs)
            if best is not None:
                reliability = float(best[0])
        out.append(
            replace(
                axis,
                mean=float(means[i]),
                std=float(max(stds[i], 1e-9)),
                reliability=reliability,
            )
        )
    return tuple(out)


def axis_stats(axes: Sequence[Axis]) -> list[dict[str, Any]]:
    return [
        {
            "pos": a.pos,
            "neg": a.neg,
            "mean": round(float(a.mean), 5),
            "std": round(float(a.std), 5),
            "reliability": round(float(a.reliability), 3),
        }
        for a in axes
    ]


def load_cohort(
    path: str | Path,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Read fingerprints, folder labels and splits from a cohort manifest."""
    data = json.loads(Path(path).read_text())
    tracks = data.get("tracks")
    if not isinstance(tracks, list) or not tracks:
        raise ValueError(f"cohort manifest {path} has no tracks")
    try:
        fps = [str(t["fp"]) for t in tracks]
        labels = np.array([str(t["label"]) for t in tracks], dtype=str)
        splits = np.array([str(t.get("split", "")) for t in tracks], dtype=str)
    except KeyError as exc:
        raise ValueError(f"cohort track missing required field {exc}") from exc
    return fps, labels, splits


def load_vectors(
    db_path: str | Path,
    fingerprints: Sequence[str] | None = None,
    *,
    version: int = EMBEDDING_VERSION,
) -> dict[str, np.ndarray]:
    """Read pooled AllMusicCaps rows of *version* from a read-only cache DB.

    Returns ``{fingerprint: float32[512]}``. Stale versions and empty/short blobs
    are absent; no FeatureCache instance is created, so no migration or backfill
    runs.
    """
    path = Path(db_path).expanduser().resolve()
    url = path.as_uri() + "?mode=ro"
    out: dict[str, np.ndarray] = {}
    with closing(sqlite3.connect(url, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        if fingerprints is None:
            rows = db.execute(
                "SELECT fingerprint, clap_embedding FROM audio_features "
                "WHERE version=? AND length(clap_embedding)=?",
                (int(version), _POOLED_BLOB_BYTES),
            ).fetchall()
            for fp, blob in rows:
                out[str(fp)] = np.frombuffer(
                    blob, dtype=np.float16
                ).astype(np.float32)
            return out
        wanted = [str(fp) for fp in fingerprints]
        unique = list(dict.fromkeys(wanted))
        for start in range(0, len(unique), 400):
            batch = unique[start : start + 400]
            placeholders = ",".join("?" for _ in batch)
            rows = db.execute(
                "SELECT fingerprint, clap_embedding FROM audio_features "
                f"WHERE fingerprint IN ({placeholders}) AND version=? "
                "AND length(clap_embedding)=?",
                (*batch, int(version), _POOLED_BLOB_BYTES),
            ).fetchall()
            for fp, blob in rows:
                out[str(fp)] = np.frombuffer(
                    blob, dtype=np.float16
                ).astype(np.float32)
    return out


def cohort_projections(
    cohort_path: str | Path,
    db_path: str | Path,
    directions: np.ndarray,
    *,
    version: int = EMBEDDING_VERSION,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Load a cohort manifest + cached vectors and return aligned projections."""
    fps, labels, splits = load_cohort(cohort_path)
    vectors = load_vectors(db_path, fps, version=version)
    keep = [i for i, fp in enumerate(fps) if fp in vectors]
    if not keep:
        raise ValueError("no cohort tracks have a matching current AllMusicCaps row")
    matrix = np.stack([vectors[fps[i]] for i in keep], axis=0)
    projections = project_vectors(matrix, directions)
    return (
        projections,
        labels[keep],
        splits[keep],
        len(fps) - len(keep),
    )


def _load_directions(
    path: str | Path | None,
    axes: Sequence[Axis],
    *,
    caption_cache: Any = None,
) -> np.ndarray:
    if path is not None:
        loaded = np.load(path)
        if hasattr(loaded, "files"):
            with loaded as archive:
                if "directions" in archive.files:
                    dirs = archive["directions"]
                else:
                    dirs = archive[archive.files[0]]
        else:
            dirs = loaded
        arr = np.asarray(dirs, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(axes):
            raise ValueError(
                f"directions {arr.shape} do not match {len(axes)} axes"
            )
        return arr
    from . import allmusiccaps
    from .clap_describe import AxisDirections, offline_caption_cache

    # The model loader logs to stdout; keep the JSON report clean on stdout.
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        allmusiccaps.load_model()
        if not allmusiccaps.is_model_ready():
            error = allmusiccaps.load_error() or "AllMusicCaps model unavailable"
            dirs = None
        else:
            error = ""
            dirs = AxisDirections(
                axes,
                caption_cache=(
                    caption_cache
                    if caption_cache is not None
                    else offline_caption_cache()
                ),
            ).directions(allmusiccaps.generate_text_embeddings)
    if captured.getvalue():
        sys.stderr.write(captured.getvalue())
    if not allmusiccaps.is_model_ready():
        raise RuntimeError(error)
    if dirs is None:
        raise RuntimeError("AllMusicCaps text encoder failed to encode axis poles")
    return dirs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("validate", "refit"), default="validate"
    )
    parser.add_argument(
        "--cohort",
        type=Path,
        default=Path("data/genre-space/first/cohort.json"),
    )
    parser.add_argument(
        "--db", type=Path, default=Path("data/audio_features.db")
    )
    parser.add_argument(
        "--directions",
        type=Path,
        default=None,
        help="optional .npy/.npz axis direction matrix (else encode poles with the local model)",
    )
    parser.add_argument(
        "--version", type=int, default=EMBEDDING_VERSION
    )
    parser.add_argument(
        "--min-d", type=float, default=MIN_COHENS_D
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="with --mode refit, write candidate axis JSON here (never the DB)",
    )
    args = parser.parse_args(argv)

    directions = _load_directions(args.directions, AXES)
    if args.mode == "validate":
        projections, labels, splits, excluded = cohort_projections(
            args.cohort, args.db, directions, version=args.version
        )
        report = validate_axes(
            projections,
            labels,
            AXES,
            splits=splits,
            min_cohens_d=args.min_d,
        )
        payload = report.to_dict()
        payload["cohort_tracks"] = int(projections.shape[0])
        payload["excluded_missing_cache"] = int(excluded)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if report.ok else 1

    vectors = load_vectors(args.db, version=args.version)
    if len(vectors) < MIN_REFERENCE_ROWS:
        print(
            f"refusing refit: {len(vectors)} current AllMusicCaps rows "
            f"(need >= {MIN_REFERENCE_ROWS})",
            file=sys.stderr,
        )
        return 2
    matrix = np.stack(list(vectors.values()), axis=0)
    proposed = refit_axes(matrix, directions, AXES)
    payload = {
        "mode": "refit-live",
        "rows": len(vectors),
        "version": int(args.version),
        "note": "mean/std refitted on live cache; reliability preserved from cohort",
        "current": axis_stats(AXES),
        "proposed": axis_stats(proposed),
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
