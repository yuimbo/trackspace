"""Golden-vector and property tests for folder swatch colours.

The vectors live in ``frontend/src/lib/dir-color-vectors.json`` and are asserted by
the frontend suite too (``frontend/src/lib/colors.test.ts``), so the two
implementations cannot drift apart. Palette coordinates are OKLCH, emitted as
sRGB hex.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from backend.services.dir_colors import dir_color

_VECTORS_PATH = (
    Path(__file__).resolve().parents[1]
    / "frontend"
    / "src"
    / "lib"
    / "dir-color-vectors.json"
)
_VECTORS: dict[str, str] = json.loads(_VECTORS_PATH.read_text(encoding="utf-8"))


def _to_oklch(color: str) -> tuple[float, float, float]:
    rgb = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [
        v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb
    ]
    lr, lg, lb = linear
    l = 0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb
    m = 0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb
    s = 0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb
    l_, m_, s_ = l ** (1 / 3), m ** (1 / 3), s ** (1 / 3)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return L, math.hypot(a, b), (math.atan2(b, a) * 180 / math.pi) % 360


def _hue_distance(a: float, b: float) -> float:
    diff = abs(a - b) % 360
    return min(diff, 360 - diff)


def test_matches_shared_golden_vectors() -> None:
    for path, expected in _VECTORS.items():
        assert dir_color(path) == expected, path


def test_empty_path_fallback() -> None:
    assert dir_color("").startswith("#")


def test_emits_in_gamut_srgb_hex() -> None:
    for path in ["", "abc12345", "abc12345/GENRES/Rock/70s"]:
        colour = dir_color(path)
        assert len(colour) == 7 and colour.startswith("#")


def test_top_level_family_shares_one_oklch_hue() -> None:
    family = [
        "abc12345/GENRES/Rock",
        "abc12345/GENRES/Rock/70s",
        "abc12345/GENRES/Rock/70s/Live",
        "abc12345/GENRES/Jazz",
    ]
    hues = [_to_oklch(dir_color(p))[2] for p in family]
    for hue in hues:
        assert _hue_distance(hue, hues[0]) < 20


def test_lightness_deviation_halves_per_level() -> None:
    base = _to_oklch(dir_color("abc12345/GENRES"))[0]
    devs = [
        abs(_to_oklch(dir_color(p))[0] - base)
        for p in [
            "abc12345/GENRES/Rock",
            "abc12345/GENRES/Rock/70s",
            "abc12345/GENRES/Rock/70s/Live",
        ]
    ]
    assert devs[0] <= 0.09
    assert devs[1] <= 0.05
    assert devs[2] <= 0.03


def test_sibling_subfolders_get_distinct_tints() -> None:
    assert dir_color("abc12345/GENRES/Rock") != dir_color("abc12345/GENRES/Jazz")


def test_siblings_differ_in_hue_even_without_contrast_spread() -> None:
    rock = "abc12345/GENRES/Rock"
    techno = "abc12345/GENRES/Techno"
    # The base sibling hue wiggle is always on, so hue separates siblings at 1×.
    unit_gap = _hue_distance(
        _to_oklch(dir_color(rock, contrast=1.0))[2],
        _to_oklch(dir_color(techno, contrast=1.0))[2],
    )
    assert unit_gap > 5
    default_gap = _hue_distance(
        _to_oklch(dir_color(rock))[2],
        _to_oklch(dir_color(techno))[2],
    )
    assert default_gap > 10


def test_sibling_hue_wiggle_decays_with_depth() -> None:
    anchor = "abc12345/GENRES"
    anchor_hue = _to_oklch(dir_color(anchor))[2]
    names = [
        "Rock",
        "Pop",
        "Jazz",
        "Blues",
        "Folk",
        "Metal",
        "House",
        "Techno",
        "Ambient",
        "Disco",
    ]
    max_devs = []
    for depth in (1, 2, 3):
        devs = []
        for name in names:
            path = anchor + "/" + "/".join([name] + [f"L{k}" for k in range(1, depth)])
            devs.append(_hue_distance(_to_oklch(dir_color(path))[2], anchor_hue))
        max_devs.append(max(devs))
    # The base wiggle (±6°) plus default contrast spread (±12°) halves per level.
    assert max_devs[0] <= 18.5
    assert max_devs[1] <= 9.5
    assert max_devs[2] <= 5.0
    assert max_devs[1] < max_devs[0]
    assert max_devs[2] < max_devs[1]


def test_deterministic() -> None:
    path = "abc12345/GENRES/Rock/70s"
    assert dir_color(path) == dir_color(path)


def test_anchors_rebase_the_hue_family() -> None:
    """A semantic anchor makes a genre its own family and its sub-genre a tint."""
    anchors = {
        "abc12345/GENRES/Rock": "abc12345/GENRES/Rock",
        "abc12345/GENRES/Rock/70s": "abc12345/GENRES/Rock",
        "abc12345/GENRES/Jazz": "abc12345/GENRES/Jazz",
    }
    rock = dir_color("abc12345/GENRES/Rock", anchors)
    rock_70s = dir_color("abc12345/GENRES/Rock/70s", anchors)
    jazz = dir_color("abc12345/GENRES/Jazz", anchors)
    # Rock and Jazz start their own families; 70s tints Rock.
    assert rock != jazz
    assert _hue_distance(_to_oklch(rock)[2], _to_oklch(rock_70s)[2]) < 20
    assert dir_color("abc12345/GENRES/Rock") != dir_color(
        "abc12345/GENRES/Rock", anchors
    )


def test_missing_anchor_falls_back_to_structural() -> None:
    structural = dir_color("abc12345/GENRES/Rock")
    anchors = {"abc12345/GENRES/Jazz": "abc12345/GENRES/Jazz"}
    assert dir_color("abc12345/GENRES/Rock", anchors) == structural
