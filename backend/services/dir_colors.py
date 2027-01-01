"""Folder swatch colours for the server-rendered folder tree.

Mirrors ``frontend/src/lib/colors.ts`` (``dirColor``) exactly: the sidebar partial
paints swatches server-side while the canvas paints the same tracks client-side, and
they must agree. Both test suites assert the same golden vectors in
``frontend/src/lib/dir-color-vectors.json``.

A folder is painted as a tint of its *anchor* — the nearest ancestor whose hue it
shares. The default anchor is structural: a root or top-level folder is its own
anchor, and a deeper folder inherits its top-level ancestor's hue. ``anchors``
overrides that per folder with the semantic anchor from
``backend/services/folder_anchors.py`` (a sub-genre anchors to its genre; an
unrelated folder is its own anchor), so ``GENRES/<genre>/<subgenre>`` reads as one
family while uncorrelated folders stay distinct. Palette coordinates are OKLCH
(fixed perceptual lightness/chroma per tier), emitted as sRGB hex; the frontend
mirrors this conversion exactly and both suites assert the golden vectors.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

_HASH_MASK = 0x3FFFF


def _hash_path(s: str, mult: int, seed: int) -> int:
    """Original 31-rolling path hash; *mult*/*seed* salt the offset channels."""
    h = seed & _HASH_MASK
    for ch in s:
        h = (h * mult + ord(ch)) & _HASH_MASK
    return h


def _signed_unit(h: int) -> float:
    """Deterministic value in [-1, 1] from a hash."""
    return (h % 2001) / 1000 - 1


# ─── OKLCH → sRGB ────────────────────────────────────────────
# Keep this bit-for-bit aligned with frontend/src/lib/colors.ts: both produce
# the shared golden vectors, so folder-tree swatches and canvas dots agree.

def _oklab_to_linear(l_ok: float, a: float, b: float) -> tuple[float, float, float]:
    l_ = l_ok + 0.3963377774 * a + 0.2158037573 * b
    m_ = l_ok - 0.1055613458 * a - 0.0638541728 * b
    s_ = l_ok - 0.0894841775 * a - 1.2914855480 * b
    lc = l_ ** 3
    mc = m_ ** 3
    sc = s_ ** 3
    return (
        4.0767416621 * lc - 3.3077115913 * mc + 0.2309699292 * sc,
        -1.2684380046 * lc + 2.6097574011 * mc - 0.3413193965 * sc,
        -0.0041960863 * lc - 0.7034186147 * mc + 1.7076147010 * sc,
    )


def _oklch_to_linear(l_ok: float, c: float, h: float) -> tuple[float, float, float]:
    rad = h * math.pi / 180
    return _oklab_to_linear(l_ok, c * math.cos(rad), c * math.sin(rad))


def _in_srgb_gamut(rgb: tuple[float, float, float]) -> bool:
    return all(0 <= channel <= 1 for channel in rgb)


def _encode_srgb(v: float) -> float:
    x = min(1.0, max(0.0, v))
    return 12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055


def _hex_byte(v: float) -> str:
    return f"{math.floor(max(0.0, min(255.0, v * 255 + 0.5))):02x}"


def oklch_to_hex(l_ok: float, c: float, h: float) -> str:
    linear = _oklch_to_linear(l_ok, c, h)
    if not _in_srgb_gamut(linear):
        lo, hi = 0.0, c
        for _ in range(24):
            mid = (lo + hi) / 2
            if _in_srgb_gamut(_oklch_to_linear(l_ok, mid, h)):
                lo = mid
            else:
                hi = mid
        linear = _oklch_to_linear(l_ok, lo, h)
    return (
        "#"
        + _hex_byte(_encode_srgb(linear[0]))
        + _hex_byte(_encode_srgb(linear[1]))
        + _hex_byte(_encode_srgb(linear[2]))
    )


# Folder palette in OKLCH: slightly darker and richer than the old HSL look.
_FOLDER_L = 0.6
_FOLDER_C = 0.19
_FOLDER_DL = 0.08
_FOLDER_DC = 0.04
_FOLDER_DH = 30.0
# Always-on sibling hue wiggle (degrees at depth 1), decaying with depth.
_FOLDER_SIBLING_DH = 6.0
_DEFAULT_COLOR_CONTRAST = 1.4


def dir_color(
    folder_path: str,
    anchors: Mapping[str, str] | None = None,
    *,
    contrast: float = _DEFAULT_COLOR_CONTRAST,
) -> str:
    if not folder_path:
        return oklch_to_hex(0.56, 0.19, 20)
    segments = folder_path.split("/")
    depth = len(segments) - 1
    anchor = anchors.get(folder_path) if anchors else None
    if not anchor:
        anchor = folder_path if depth <= 1 else f"{segments[0]}/{segments[1]}"
    below = depth - anchor.count("/")
    anchor_hue = _hash_path(anchor, 31, 0) % 360
    if below <= 0:
        return oklch_to_hex(_FOLDER_L, _FOLDER_C, anchor_hue)

    # A subtree stays in the anchor's hue region; hue, lightness and chroma
    # deviate deterministically, halving per nesting level below the anchor.
    # The sibling hue wiggle is always on so same-depth siblings separate; the
    # contrast multiplier adds hue spread on top. The anchor itself is fixed.
    f = 0.5 ** (below - 1)
    spread = max(0.0, contrast - 1.0)
    dh = (
        _signed_unit(_hash_path(folder_path, 29, 5))
        * (_FOLDER_SIBLING_DH + _FOLDER_DH * spread)
        * f
    )
    dl = _signed_unit(_hash_path(folder_path, 7, 11)) * _FOLDER_DL * f
    dc = _signed_unit(_hash_path(folder_path, 13, 23)) * _FOLDER_DC * f
    hue = (anchor_hue + dh) % 360
    return oklch_to_hex(_FOLDER_L + dl, _FOLDER_C + dc, hue)
