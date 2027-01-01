"""Resolve track infos through the shared signature-keyed cache when wired."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)


def resolve_track_infos(
    folder: str,
    recursive: bool,
    *,
    build_track_infos_fn: Callable[[str, bool], list[dict[str, Any]]],
    track_infos_cached: Callable[[str, bool, str], list[dict[str, Any]]] | None = None,
    library_mtime_signature: Callable[[str, bool], str] | None = None,
    signature: str | None = None,
) -> list[dict[str, Any]]:
    """Return track infos via the cache, falling back to a fresh walk.

    Route fan-outs that need the same path+fingerprint snapshot as status and
    projection reuse ``track_infos_cached`` (keyed by the library signature), so
    they do not pay a full tree walk plus metadata read per request. Test
    blueprints without the cache callbacks, or a failing cache hook, fall back to
    the injected builder.
    """
    if track_infos_cached is not None and (
        signature is not None or library_mtime_signature is not None
    ):
        try:
            if signature is not None:
                lib_sig = signature
            else:
                assert library_mtime_signature is not None
                lib_sig = library_mtime_signature(folder, recursive)
            infos = track_infos_cached(folder, recursive, lib_sig)
        except Exception:
            log.debug(
                "Cached track infos unavailable for %s; rebuilding",
                folder,
                exc_info=True,
            )
            infos = None
        if infos is not None:
            return infos
    return build_track_infos_fn(folder, recursive)
