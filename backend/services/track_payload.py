from __future__ import annotations

import math
import os
from collections.abc import Callable
from typing import Any

from backend import catalogue, key_predictions
from backend.metadata import key_fifths_mode
from backend.services.library_context import LEGACY_LIBRARY_ID, current_library_id
from backend.tempo_resolver import ranked_snapshot, resolve_tempo
from backend.tuning import BPM_HI, BPM_LO


def track_dict_from_read(
    path: str,
    info: dict[str, Any],
    *,
    virtual_from_abs: Callable[[str], str],
    display_bpm_key: Callable[[Any], tuple[int | None, str | None]],
    get_audio_features: Callable[[str], Any | None],
    feat_by_fp: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One API track object from a filesystem path and _cached_read_all payload."""
    rel_path = virtual_from_abs(path)
    folder_rel = virtual_from_abs(os.path.dirname(path))
    fp = info.get("fingerprint")
    bpm: int | None = None
    musical_key: str | None = None
    audio_features_payload: dict[str, float] | None = None
    if isinstance(fp, str) and fp:
        arr = feat_by_fp.get(fp) if feat_by_fp is not None else get_audio_features(fp)
        if arr is not None:
            bpm, musical_key = display_bpm_key(arr)
            try:
                flat = arr.flatten()
                tempo_norm = float(flat[0])
                kc = float(flat[1])
                ks = float(flat[2])
                mode = float(flat[3])
                energy_norm = float(flat[4])
                dance = float(flat[5])
                key_norm = (math.atan2(ks, kc) / (2 * math.pi) + 0.5) % 1.0
                audio_features_payload = {
                    "tempo": tempo_norm,
                    "key": key_norm,
                    "mode": mode,
                    "energy": energy_norm,
                    "danceability": dance,
                }
            except (IndexError, TypeError, ValueError):
                audio_features_payload = None
    track = {
        "path": rel_path,
        "filename": os.path.basename(path),
        "folder": folder_rel,
        "artist": info.get("artist", ""),
        "title": info.get("title", ""),
        "fingerprint": info.get("fingerprint"),
        "bpm": bpm,
        "musical_key": musical_key,
        "audio_features": audio_features_payload,
    }
    # Keep measured DSP, embedded tags and optional model predictions distinct.
    # A track can have an ID3 key even before its fingerprint or DSP is ready.
    if "embedded_bpm" in info:
        track["embedded_bpm"] = info["embedded_bpm"]
    source = "embedded_key"
    key = info.get(source)
    if not key and isinstance(fp, str) and fp:
        source = "predicted_key"
        key = key_predictions.lookup(fp)
    ranked = None
    # Offline catalogue and section snapshots are scoped to roots.json.
    if isinstance(fp, str) and fp and current_library_id() == LEGACY_LIBRARY_ID:
        if source == "predicted_key" and key and key_predictions.fused_key(fp):
            track["key_fused"] = True
        data_dir = key_predictions.data_dir()
        ranked = ranked_snapshot(data_dir).get(fp)
        pulse = key_predictions.tempo_snapshot(data_dir).get(fp)
        if pulse is not None:
            track["fused_bpm"] = pulse
        reference = catalogue.lookup(fp)
        if reference.get("key") in key_predictions.LABELS:
            track["catalogue_key"] = reference["key"]
        tempo = reference.get("bpm")
        if type(tempo) in (float, int) and 0 < tempo <= 400:
            track["catalogue_bpm"] = tempo
    # Preserve the cached float for spiral geometry. The legacy bpm field
    # rounds to whole beats for display and can collapse neighbouring tracks.
    audio_bpm = bpm
    if audio_features_payload is not None:
        audio_bpm = BPM_LO + audio_features_payload["tempo"] * (BPM_HI - BPM_LO)
    resolved = resolve_tempo(audio=audio_bpm, sections=track.get("fused_bpm"),
                             catalogue=track.get("catalogue_bpm"), tag=track.get("embedded_bpm"),
                             ranked=ranked)
    if resolved is not None:
        track["resolved_bpm"] = resolved.bpm
        track["tempo_source"] = resolved.source
    parsed = key_fifths_mode(key)
    if parsed is not None:
        track[source] = key
        # Same half-turn offset as audio_features.key above.
        track[source + "_turns"] = (parsed[0] + 6) % 12 / 12
    return track


def build_track_list(
    paths: list[str],
    results: dict[str, dict[str, Any]],
    *,
    track_dict_builder: Callable[..., dict[str, Any]],
    get_all_audio_features: Callable[[list[str]], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert path->data mapping into the track dicts the frontend expects."""
    fps_ordered: list[str] = []
    seen: set[str] = set()
    for path in paths:
        fp = results.get(path, {}).get("fingerprint")
        if not isinstance(fp, str) or not fp or fp in seen:
            continue
        seen.add(fp)
        fps_ordered.append(fp)

    feat_map = get_all_audio_features(fps_ordered) if fps_ordered else {}
    return [track_dict_builder(path, results.get(path, {}), feat_by_fp=feat_map) for path in paths]
