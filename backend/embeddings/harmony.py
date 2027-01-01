"""Path-specific tonal evidence for the Harmony lens's calibrated MERT L4 rows."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping

import numpy as np

from backend import key_predictions
from backend.metadata import key_fifths_mode
from .feature_encoding import camelot_xy

HARMONY_SOURCES = ("mert_l4",)
HARMONY_VERSION = "harmony-v1"

# Typical squared L4 distance is 1 after reference calibration. Two unrelated
# tagged keys add about 2 × .26². Estimated keys get a gentler pull, and unknown
# keys sit at the origin, equally far from every known key of a given strength.
_TAG = 0.26
_MODEL = 0.20
_DSP = 0.12


def _preferred(info: dict, lookup: Callable[[str], str | None]) -> tuple[int, int, float] | None:
    key = key_fifths_mode(info.get("embedded_key"))
    if key is not None:
        return (*key, _TAG)
    key = key_fifths_mode(lookup(info["fingerprint"]))
    return (*key, _MODEL) if key is not None else None


def harmony_digest(
    infos: list[dict], eligible: list[str], features: Mapping[str, object]
) -> str:
    """Revision input in sorted path order, with no audio vector reads.

    A DSP row is immutable for a fingerprint and FEATURES_VERSION, which the
    revision already includes. Track the arrival of that row only if used.
    """
    by_path = {t["path"]: t for t in infos}
    digest = hashlib.sha256(HARMONY_VERSION.encode())
    for path in eligible:
        info = by_path[path]
        fp = info["fingerprint"]
        key = _preferred(info, key_predictions.lookup)
        digest.update(f"{fp}:{key if key else fp in features}\0".encode())
    return digest.hexdigest()


def harmony_block(
    infos: list[dict],
    fetch_features: Callable[[list[str]], Mapping[str, np.ndarray]],
    *,
    lookup: Callable[[str], str | None] | None = None,
) -> np.ndarray:
    """Keep input order and preserve distinct tags on duplicate audio."""
    keys = [_preferred(info, lookup or key_predictions.lookup) for info in infos]
    missing = [t["fingerprint"] for t, key in zip(infos, keys) if key is None]
    features = fetch_features(missing) if missing else {}
    block = np.zeros((len(infos), 3), dtype=np.float32)
    for i, key in enumerate(keys):
        if key is None:
            row = features.get(infos[i]["fingerprint"])
            if row is None or len(row) < 4:
                continue
            c, s, mode = map(float, row[1:4])
            if not all(map(math.isfinite, (c, s, mode))) or math.hypot(c, s) < 1e-6:
                continue
            strength = _DSP
        else:
            fifths, mode, strength = key
            angle = fifths * math.pi / 6
            c, s = math.cos(angle), math.sin(angle)
        # Reuse the wheel's relative-minor rotation. Separate mode from hue
        # so a change of fifth has the same cost on either ring.
        x, y = camelot_xy(c, s, mode)
        radius = math.hypot(x, y)
        scale = strength / math.hypot(1, 0.45)
        block[i] = (scale * x / radius, scale * y / radius,
                    scale * (0.45 if mode >= 0.5 else -0.45))
    return block
