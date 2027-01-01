"""Optional, offline MERT key estimates. A restart picks up a new snapshot."""
from __future__ import annotations

import json
import logging
import math
import os
from functools import lru_cache
from pathlib import Path

from backend.embeddings.versions import FEATURES_VERSION, MERT_VERSION
from backend.services.library_context import LEGACY_LIBRARY_ID, current_library_id

_DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
VERSION = 1
FILENAME = "key_predictions.json"
# Index by tonic in fifths, then mode. Matches audio_features_display_bpm_key.
_TONICS = ("C", "G", "D", "A", "E", "B", "F#", "Db", "Ab", "Eb", "Bb", "F")
LABELS = _TONICS + tuple(name + "m" for name in _TONICS)
MIN_SCORE = 0.5
FUSED_FILENAME = "fused_keys.json"
FUSION_VERSION = 1
TEMPO_VERSION = 1


def data_dir() -> Path:
    return Path(os.environ.get("TRACKSPACE_DATA_DIR") or _DEFAULT_DATA_DIR)


@lru_cache(maxsize=4)
def _load(path: Path) -> dict[str, str]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("version") != VERSION or raw.get("mert") != MERT_VERSION:
            return {}
        if path.name == FUSED_FILENAME and (
            raw.get("fusion_version") != FUSION_VERSION or raw.get("features") != FEATURES_VERSION
        ):
            return {}
        predictions = {}
        for fp, scores in raw["scores"].items():
            if not isinstance(scores, list) or len(scores) != len(LABELS):
                continue
            if not all(isinstance(s, (float, int)) and 0 <= s <= 1 for s in scores):
                continue
            if not math.isclose(sum(scores), 1, abs_tol=1e-5):
                continue
            best = max(scores)
            if best >= MIN_SCORE and scores.count(best) == 1:
                predictions[fp] = LABELS[scores.index(best)]
        return predictions
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, KeyError, AttributeError):
        logging.getLogger(__name__).warning("Ignoring invalid key predictions in %s", path)
        return {}


def lookup(fp: str) -> str | None:
    if current_library_id() != LEGACY_LIBRARY_ID:
        return None
    return fused_key(fp) or (_load(data_dir() / FILENAME).get(fp) if fp else None)


def fused_key(fp: str) -> str | None:
    return _load(data_dir() / FUSED_FILENAME).get(fp) if fp else None


@lru_cache(maxsize=4)
def tempo_snapshot(root: Path) -> dict[str, float]:
    try:
        raw = json.loads((root / "fused_tempo.json").read_text())
        if raw.get("version") != TEMPO_VERSION or raw.get("features_version") != FEATURES_VERSION:
            return {}
        return {
            fp: row["bpm"] for fp, row in raw["tracks"].items()
            if isinstance(row, dict) and row.get("votes") in (2, 3)
            and type(row.get("bpm")) in (float, int) and 60 <= row["bpm"] <= 200
        }
    except (OSError, ValueError, KeyError, AttributeError):
        return {}
