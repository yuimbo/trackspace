"""Lightweight per-source cache version constants.

Encoder modules re-export these so existing imports stay unchanged; tooling
such as the embedding-bundle CLI can read them without importing torch/librosa.
"""

from __future__ import annotations

#: Production AllMusicCaps encoder version (also the legacy CLAP cache source id).
EMBEDDING_VERSION = 6
#: The legacy LAION CLAP encoder remains only for the offline eval toolkit.
CLAP_LEGACY_EMBEDDING_VERSION = 5
MAEST_VERSION = 2
MAEST_LAYER7_VERSION = 2
MERT_VERSION = 7
FEATURES_VERSION = 9
RHYTHM_VERSION = 2
STRUCTURE_VERSION = 2
