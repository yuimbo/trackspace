"""MERT probe layers captured in production and their cache source names.

Kept in a light import-only module so the cache, pipeline, bundle and encoder can
share one layer list without importing torch at module load.
"""

from __future__ import annotations

MERT_LAYER_BLOCKS: tuple[int, ...] = (1, 4, 14, 16, 19, 23)
MERT_LAYER_SOURCES: tuple[str, ...] = tuple(
    f"mert_l{block}" for block in MERT_LAYER_BLOCKS
)
