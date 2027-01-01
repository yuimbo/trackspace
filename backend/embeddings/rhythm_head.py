"""Small, library-specific soft rhythm vectors, produced by benchmark_rhythm."""
from __future__ import annotations

import hashlib
import logging
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from backend.key_predictions import data_dir
from backend.services.library_context import LEGACY_LIBRARY_ID, current_library_id
from .versions import FEATURES_VERSION, MERT_VERSION, RHYTHM_VERSION

SOURCES = ("mert_l21",)
FILENAME = "rhythm_head.npz"
VERSION = 1
PERCUSSION_FILENAME = "rhythm_head_percussion.npz"
PERCUSSION_VERSION = 1


@lru_cache(maxsize=2)
def _load(path: Path, baseline_token: str | None = None):
    try:
        with np.load(path, allow_pickle=False) as store:
            if store["versions"].tolist() != [VERSION, MERT_VERSION, RHYTHM_VERSION]:
                return None
            if baseline_token is not None and (
                store["baseline_token"].item() != baseline_token
                or store["percussion_versions"].tolist() != [PERCUSSION_VERSION, FEATURES_VERSION]
            ):
                return None
            fps = store["fps"].tolist()
            rows = store["vectors"].astype(np.float32)
            if (not fps or rows.ndim != 2 or rows.shape[0] != len(fps)
                    or not 1 <= rows.shape[1] <= 256 or not np.isfinite(rows).all()
                    or not all(isinstance(fp, str) for fp in fps) or len(set(fps)) != len(fps)):
                return None
        h = hashlib.sha256(rows.tobytes())
        h.update("\0".join(fps).encode())
        return h.hexdigest(), dict(zip(fps, rows))
    except FileNotFoundError:
        return None
    except (OSError, EOFError, ValueError, TypeError, KeyError, BadZipFile):
        logging.getLogger(__name__).warning("Ignoring invalid Rhythm snapshot %s", path)
        return None


def snapshot():
    # The offline training cohort belongs to roots.json, even when a user
    # library contains a copy of the same recording.
    if current_library_id() != LEGACY_LIBRARY_ID:
        return None
    root = data_dir()
    baseline = _load(root / FILENAME)
    if baseline:
        return _load(root / PERCUSSION_FILENAME, baseline[0]) or baseline
    return None


def block(fps: list[str]):
    model = snapshot()
    if not model:
        return None, ""
    token, rows = model
    zero = np.zeros_like(next(iter(rows.values())))
    return np.stack([rows.get(fp, zero) for fp in fps]), token


def revision(infos, eligible):
    model = snapshot()
    if not model:
        return None
    mapping = {t["path"]: t.get("fingerprint") for t in infos}
    digest = hashlib.sha256(model[0].encode())
    for path in eligible:
        digest.update((mapping[path] or "").encode() + b"\0")
    return digest.hexdigest()
