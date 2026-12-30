"""MERT layers captured in production and their cache source names.

Kept in a light import-only module so the cache, pipeline, bundle and encoder can
share one layer list without importing torch at module load. Production stores all
24 hidden layers so all-layer probes are covered; the offline genre/musical
experiments still use the original six probe blocks.
"""

from __future__ import annotations

MERT_CAPTURE_BLOCKS: tuple[int, ...] = tuple(range(1, 25))
MERT_PROBE_BLOCKS: tuple[int, ...] = (1, 4, 14, 16, 19, 23)
#: Backwards-compatible name for the production capture set.
MERT_LAYER_BLOCKS: tuple[int, ...] = MERT_CAPTURE_BLOCKS
MERT_LAYER_SOURCES: tuple[str, ...] = tuple(
    f"mert_l{block}" for block in MERT_LAYER_BLOCKS
)
