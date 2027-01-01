"""Opt-in ReccoBeats snapshot. Only validated ISRCs are sent, never files."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from backend import key_predictions as keys

FILENAME = "reccobeats.json"
ENDPOINT = "https://api.reccobeats.com/v1/audio-features?ids="
ISRC = re.compile(r"[A-Z]{2}[A-Z0-9]{3}[0-9]{7}")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def parse_batch(payload: dict, requested: list[str]) -> dict:
    """Match by recording ID even if the response is partial or reordered."""
    if not isinstance(payload, dict) or not isinstance(payload.get("content"), list):
        raise ValueError("Malformed ReccoBeats response")
    found = {}
    for item in payload["content"]:
        if not isinstance(item, dict):
            continue
        code = item.get("isrc")
        if code not in requested:
            continue
        row = {}
        pitch, mode = item.get("key"), item.get("mode")
        if type(pitch) is int and 0 <= pitch < 12 and type(mode) is int and mode in (0, 1):
            row["key"] = keys.LABELS[(pitch * 7) % 12 + 12 * (1 - mode)]
        bpm = item.get("tempo")
        if type(bpm) in (float, int) and 0 < bpm <= 400 and math.isfinite(bpm):
            row["bpm"] = bpm
        if row:
            # Reject conflicting catalogue releases of the same recording.
            found[code] = row if found.get(code, row) == row else None
    return {code: row for code, row in found.items() if row}


def fetch(batch):
    if not 1 <= len(batch) <= 40 or not all(ISRC.fullmatch(code) for code in batch):
        raise ValueError("Invalid ISRC batch")
    req = Request(ENDPOINT + ",".join(batch),
                  headers={"User-Agent": "Trackspace/1.0", "Accept": "application/json"})
    for attempt in range(3):
        try:
            with build_opener(_NoRedirect).open(req, timeout=20) as response:
                return parse_batch(json.loads(response.read(2_000_000)), batch)
        except HTTPError as exc:
            with exc:
                if exc.code == 404:
                    return {}
                if exc.code not in (429, 502, 503, 504) or attempt == 2:
                    raise
                delay = int(exc.headers.get("Retry-After", 5 * (attempt + 1)))
                if delay > 90:
                    raise
                time.sleep(max(delay, 1))


def read(path: Path):
    try:
        data = json.loads(path.read_text())
        if (isinstance(data, dict) and data.get("version") == 1
                and isinstance(data.get("records"), dict) and isinstance(data.get("by_fp"), dict)):
            return data
    except (OSError, ValueError):
        pass
    return {"version": 1, "records": {}, "by_fp": {}}


@lru_cache(maxsize=4)
def _snapshot(path):
    return read(path)


def lookup(fp):
    data = _snapshot(keys.data_dir() / FILENAME)
    code = data["by_fp"].get(fp)
    if not isinstance(code, str):
        return {}
    row = data["records"].get(code)
    return row if isinstance(row, dict) else {}


def save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as out:
        json.dump(data, out, allow_nan=False)
    os.replace(out.name, path)


def sync(path, tags, refresh=False):
    data = read(path)
    mapping = {fp: t["isrc"] for fp, t in tags.items() if t.get("isrc")}
    pending = sorted(set(mapping.values()) - (set() if refresh else data["records"].keys()))
    data["by_fp"] = mapping
    for start in range(0, len(pending), 40):
        if start:
            time.sleep(1)
        batch = pending[start:start + 40]
        result = fetch(batch)
        stamp = datetime.now(timezone.utc).isoformat()
        for code in batch:
            data["records"][code] = dict(result.get(code, {}), retrieved=stamp)
        save(path, data)
    if not pending:
        save(path, data)
    return data


def main():
    from backend.benchmark_keys import references
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=keys.data_dir())
    parser.add_argument("--fetch", action="store_true", help="Send ID3 ISRCs to api.reccobeats.com")
    parser.add_argument("--refresh", action="store_true", help="With --fetch, repeat known lookups")
    args = parser.parse_args()
    if args.refresh and not args.fetch:
        parser.error("--refresh requires --fetch")
    root = args.data_dir
    tags = references(root)
    path = root / FILENAME
    try:
        data = sync(path, tags, args.refresh) if args.fetch else read(path)
    except (OSError, ValueError) as exc:
        parser.error(f"Catalogue unavailable ({exc}). Completed batches retained.")
    print(json.dumps(benchmark(root, tags, data), indent=2))


def benchmark(root, tags, data):
    from backend.benchmark_keys import cohort, fit, metrics
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.preprocessing import normalize
    import numpy as np
    from backend.benchmark_keys import _read_db, load_excerpts
    from backend.benchmark_tempo import metrics as tempo_metrics
    from backend.embeddings.versions import FEATURES_VERSION
    from backend import fusion
    from backend.tuning import BPM_LO, BPM_HI

    rows = {fp: data["records"].get(tag.get("isrc"), {}) for fp, tag in tags.items()}
    snapshot = keys.tempo_snapshot(root)
    tempo = {"cached": [], "sections_with_fallback": [], "catalogue": []}
    with _read_db(root / "audio_features.db") as db:
        for fp, blob in db.execute(
            "SELECT fingerprint,features FROM audio_features WHERE features_version=? AND length(features)=24",
            (FEATURES_VERSION,),
        ):
            ref = tags.get(fp, {}).get("embedded_bpm")
            external_bpm = rows.get(fp, {}).get("bpm")
            if not ref or not external_bpm:
                continue
            t = float(np.frombuffer(blob, np.float32)[0])
            if not 0 <= t <= 1:
                continue
            cached = BPM_LO + t * (BPM_HI - BPM_LO)
            tempo["cached"].append(cached / ref)
            tempo["sections_with_fallback"].append(snapshot.get(fp, cached) / ref)
            tempo["catalogue"].append(external_bpm / ref)
    report = dict(tracks=len(tags), with_isrc=sum(bool(t.get("isrc")) for t in tags.values()),
                  checked=sum(bool(r) for r in rows.values()),
                  catalogue_keys=sum("key" in r for r in rows.values()),
                  catalogue_tempi=sum("bpm" in r for r in rows.values()),
                  bpm={k: tempo_metrics(v) for k, v in tempo.items()})
    if not report["catalogue_keys"]:
        return report
    try:
        fps, x, y, dsp, groups, _ = cohort(root, tags)
    except ValueError as exc:
        report["key_benchmark_skipped"] = str(exc)
        return report
    external = np.array([keys.LABELS.index(rows[fp]["key"]) if rows[fp].get("key") in keys.LABELS
                         else -1 for fp in fps])
    matched = (external >= 0) & (y >= 0) & (dsp >= 0)
    report["catalogue_vs_tags"] = metrics(y[matched], external[matched])
    report["dsp_vs_tags"] = metrics(y[matched], dsp[matched])
    known = np.flatnonzero((y >= 0) & (groups != ""))
    if np.unique(groups[known]).size >= 2:
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=42)
                      .split(known, groups=groups[known]))
        train = known[tr]
        test = known[te][matched[known[te]]]
        if test.size and np.unique(y[train]).size == 24:
            probs = fit(x[train], y[train]).predict_proba(normalize(x[test]))
            chosen = np.where(probs.max(1) >= keys.MIN_SCORE, probs.argmax(1), dsp[test])
            report["heldout"] = dict(current=metrics(y[test], chosen),
                                     catalogue=metrics(y[test], external[test]))
            try:
                fused = fusion.predict(x, y, dsp, groups, load_excerpts(root, fps), train, test, fit)
                selected = np.where(fused.max(1) >= keys.MIN_SCORE, fused.argmax(1), chosen)
                report["heldout"]["fusion"] = metrics(y[test], selected)
            except ValueError as exc:
                report["fusion_skipped"] = str(exc)
    return report


if __name__ == "__main__":
    main()
