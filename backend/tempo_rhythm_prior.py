"""Artist-disjoint tempo evidence from similar rhythm embeddings."""
from __future__ import annotations

import numpy as np

from backend.benchmark_rhythm import read_db
from backend.embeddings.versions import MERT_VERSION

# Compare alternatives at nearby metrical levels only. Do not invent a
# candidate at a tempo unsupported by the track's own detector evidence.
METRICAL_RATIOS = np.array([.50, 2 / 3, .75, 4 / 3, 1.50, 2.])
N_NEIGHBOURS = 24


def load_vectors(root):
    """Only use raw audio embeddings. The displayed map includes genre labels."""
    with read_db(root / "audio_features.db") as db:
        return {
            fp: vector for fp, blob in db.execute(
                """SELECT fingerprint, mert_l21 FROM audio_features
                   WHERE mert_version=? AND length(mert_l21)=2048""",
                (MERT_VERSION,),
            )
            if np.isfinite(vector := np.frombuffer(blob, np.float16)).all() and np.any(vector)
        }


def distinct_neighbours(distances, artists, query_artist):
    """Each neighbouring artist contributes at most one recording."""
    order = np.argsort(distances, kind="stable")
    matching = []
    used = {query_artist, ""}
    for j in order:
        artist = artists[j]
        if artist in used:
            continue
        matching.append(j)
        used.add(artist)
        if len(matching) == N_NEIGHBOURS:
            break
    return np.array(matching, dtype=np.intp)


def _normalize(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-8)


def neighbour_support(rows, candidates, training, queries, vectors, timing):
    """Soft support for each candidate BPM from nearby artists' reference tempos.

    Fit embedding centring and rhythmic scaling on the same reference artists.
    Query artist and missing labels never vote. The timings are auxiliary
    acoustic measurements rather than genre-folder assignments.
    """
    refs = [i for i in training if rows[i].fp in vectors and rows[i].artist]
    ids = [i for i in queries if rows[i].fp in vectors]
    if len(refs) < N_NEIGHBOURS or not ids:
        return {}
    artists = [rows[i].artist for i in refs]
    tags = np.array([rows[i].tag for i in refs])
    reference = np.array([vectors[rows[i].fp] for i in refs], dtype=np.float32)
    center = reference.mean(axis=0)
    reference = _normalize(reference - center)
    # Missing timing descriptors should not move an embedding towards another
    # track with a missing measurement. Use reference medians for those rows.
    observed_timing = [timing[rows[i].fp] for i in refs if rows[i].fp in timing]
    if observed_timing:
        median = np.median(observed_timing, axis=0).astype(np.float32)
        scale = np.maximum(np.std(observed_timing, axis=0).astype(np.float32), 1e-5)

        def timing_features(indices):
            values = np.array([timing.get(rows[i].fp, median) for i in indices], dtype=np.float32)
            return np.clip((values - median) / scale, -3, 3) / np.sqrt(len(median))

        reference_timing = timing_features(refs)
    result = {}
    for start in range(0, len(ids), 128):
        batch = ids[start:start + 128]
        embedding = np.array([vectors[rows[i].fp] for i in batch], dtype=np.float32)
        distances = 1 - _normalize(embedding - center) @ reference.T
        if observed_timing:
            from scipy.spatial.distance import cdist

            distances += .10 * cdist(timing_features(batch), reference_timing, metric="sqeuclidean")
        for i, d in zip(batch, distances):
            near = distinct_neighbours(d, artists, rows[i].artist)
            if len(near) < N_NEIGHBOURS:
                continue
            weights = np.exp(-(d[near] - d[near[0]]) / .10)
            weights /= weights.sum()
            ratio = np.log2(candidates[i][:, None] / tags[near])
            result[i] = np.exp(-.5 * (ratio / .075) ** 2) @ weights
    return result


def metrical_alternative(candidates, scores, support, anchor, margin, minimum_score):
    """An audio-supported alternate must gain strong votes over the anchor."""
    ratio = candidates[:, None] / anchor / METRICAL_RATIOS
    eligible = (scores >= minimum_score) & np.any(np.abs(ratio - 1) <= .045, axis=1)
    if not eligible.any():
        return anchor
    anchor_index = int(np.argmin(np.abs(candidates / anchor - 1)))
    best_index = int(np.argmax(np.where(eligible, support, -1.)))
    if support[best_index] < .20 or support[best_index] - support[anchor_index] < margin:
        return anchor
    return float(candidates[best_index])
