"""In-memory cache for the most recent clustering result, per library.

Kept in memory rather than SQLite: a full re-cluster of the real library takes a
few seconds, so persistence would buy little and add an invalidation problem.
The revision guards staleness. Requested source weights and feature recipes live
on the store because they are settings, not per-job arguments.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from backend.embeddings.clustering import ClusterResult
from backend.embeddings.layout import (
    features_recipe_token,
    normalize_feature_recipe,
)
from backend.services.library_context import (
    LEGACY_LIBRARY_ID,
    current_library_id,
)
from backend.tuning import FROZEN_FEATURES_BLEND


class ClusterStore:
    """Holds the most recent :class:`ClusterResult` plus a path→cluster index.

    Kept in memory rather than SQLite: a full re-cluster of the real library
    takes a few seconds, so persistence would buy little and add an
    invalidation problem. The revision guards staleness.

    The store also owns the *requested* source weights (``None`` = frozen
    defaults). Weights are a setting, not a per-job argument, because re-clusters are
    also triggered automatically when an analysis stage drains; a per-job payload
    would let those automatic runs silently revert to the defaults.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._result: ClusterResult | None = None
        self._computed_at: float = 0.0
        self._weights: dict[str, float] | None = None
        self._feature_mask: np.ndarray | None = None
        self._features_blend: float | None = None

    def set(self, result: ClusterResult | None) -> None:
        with self._lock:
            self._result = result
            self._computed_at = time.time()

    def get(self) -> ClusterResult | None:
        with self._lock:
            return self._result

    def revision(self) -> str | None:
        with self._lock:
            return self._result.revision if self._result else None

    def computed_at(self) -> float:
        with self._lock:
            return self._computed_at

    def set_weights(self, weights: dict[str, float] | None) -> None:
        """Set the requested source weights (``None`` restores the defaults)."""
        with self._lock:
            self._weights = dict(weights) if weights else None

    def weights(self) -> dict[str, float] | None:
        with self._lock:
            return dict(self._weights) if self._weights else None

    def set_feature_recipe(
        self,
        feature_mask: np.ndarray | None = None,
        features_blend: float | None = None,
    ) -> None:
        """Set the requested audio-feature recipe (both ``None`` restores defaults).

        Stored like *weights* so automatic re-clusters keep the same effective
        ``features`` block as the map request that tuned it.
        """
        with self._lock:
            if feature_mask is None and features_blend is None:
                self._feature_mask = None
                self._features_blend = None
                return
            mask, blend = normalize_feature_recipe(
                feature_mask,
                FROZEN_FEATURES_BLEND
                if features_blend is None
                else float(features_blend),
            )
            self._feature_mask = mask
            self._features_blend = blend

    def feature_recipe(self) -> tuple[np.ndarray, float] | None:
        """Requested ``(mask, blend)``, or ``None`` for the frozen defaults."""
        with self._lock:
            if self._feature_mask is None or self._features_blend is None:
                return None
            return self._feature_mask.copy(), float(self._features_blend)

    def requested_features(self) -> dict[str, Any] | None:
        recipe = self.feature_recipe()
        if recipe is None:
            return None
        mask, blend = recipe
        return {
            "blend": float(blend),
            "mask": [float(v) for v in mask],
            "token": features_recipe_token(mask, blend),
        }

    def assignments_for(self, resolution: float) -> dict[str, int]:
        """path → cluster id at the nearest available resolution."""
        with self._lock:
            res = self._result
        if res is None:
            return {}
        level = res.level(resolution)
        if level is None:
            return {}
        return {p: int(level.labels[i]) for i, p in enumerate(res.paths)}

    def summary(self) -> dict[str, Any]:
        requested = self.weights()
        requested_features = self.requested_features()
        with self._lock:
            res = self._result
            at = self._computed_at
        if res is None:
            return {
                "available": False,
                "requested_weights": requested,
                "requested_features": requested_features,
            }
        return {
            "available": True,
            "computed_at": at,
            "requested_weights": requested,
            "requested_features": requested_features,
            **res.as_dict(),
        }


class LibraryClusterStores:
    """Map of library id → :class:`ClusterStore`.

    The HTTP routes and helpers were written against a single store and call
    ``get/set/revision/weights/summary`` without a library argument; this facade
    keeps those signatures and resolves the store from the current
    :mod:`library_context` (legacy library outside any request/job). Background
    handlers pin the library via :func:`library_context` too, so every access
    for one request/job hits the same store.
    """

    def __init__(self) -> None:
        self._stores: dict[str, ClusterStore] = {}
        self._lock = threading.RLock()

    def for_library(self, library_id: str | None) -> ClusterStore:
        lib = library_id or LEGACY_LIBRARY_ID
        with self._lock:
            store = self._stores.get(lib)
            if store is None:
                store = ClusterStore()
                self._stores[lib] = store
            return store

    def _current(self) -> ClusterStore:
        return self.for_library(current_library_id())

    def set(self, result: Any) -> None:
        self._current().set(result)

    def get(self) -> Any:
        return self._current().get()

    def revision(self) -> str | None:
        return self._current().revision()

    def computed_at(self) -> float:
        return self._current().computed_at()

    def set_weights(self, weights: dict[str, float] | None) -> None:
        self._current().set_weights(weights)

    def weights(self) -> dict[str, float] | None:
        return self._current().weights()

    def set_feature_recipe(
        self,
        feature_mask: np.ndarray | None = None,
        features_blend: float | None = None,
    ) -> None:
        self._current().set_feature_recipe(feature_mask, features_blend)

    def feature_recipe(self) -> tuple[np.ndarray, float] | None:
        return self._current().feature_recipe()

    def requested_features(self) -> dict[str, Any] | None:
        return self._current().requested_features()

    def assignments_for(self, resolution: float) -> dict[str, int]:
        return self._current().assignments_for(resolution)

    def summary(self) -> dict[str, Any]:
        return self._current().summary()
