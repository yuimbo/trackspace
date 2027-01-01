from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

from backend.embeddings.coverage import CachedSourceMaps, eligible_paths_for_projection
from backend.embeddings import rhythm_head
from backend.embeddings.harmony import HARMONY_SOURCES, harmony_digest
from backend.embeddings.layout_revision import compute_layout_revision
from backend.embeddings.projection_config import (
    FROZEN_SOURCES,
    REQUIRED_SOURCES,
    recipe_for,
)
from backend.services.projection_request import (
    effective_source_weights,
    projection_tuning_deviations,
)


def optional_coverage_digest(
    infos: list[dict[str, Any]],
    maps: CachedSourceMaps,
    eligible_paths: Sequence[str],
    optional_sources: Sequence[str],
) -> str | None:
    """Digest of optional-source presence over the eligible tracks.

    *optional_sources* are the lens's sources outside its required set that carry a
    nonzero effective weight: tracks lacking them are still placed with a zero row,
    and a zero-weight source cannot affect the coordinates. The digest records, per
    optional source, a bitmask over *eligible_paths* (already sorted) in fingerprint
    space, so it changes when an optional row appears or disappears for an eligible
    track and is independent of input ordering and of unrelated cache rows. Returns
    ``None`` when there are no such sources so those revisions stay unchanged.
    """
    optional = tuple(optional_sources)
    if not optional:
        return None
    fp_by_path = {
        t["path"]: t.get("fingerprint") for t in infos if t.get("path")
    }
    fps = [fp_by_path.get(p) or "" for p in eligible_paths]
    h = hashlib.sha256(b"optional-coverage-v1\0")
    for source in sorted(optional):
        present: Mapping[str, object] = maps.for_source(source)
        bits = bytearray(len(fps))
        for i, fp in enumerate(fps):
            if fp and fp in present:
                bits[i] = 1
        h.update(source.encode("utf-8"))
        h.update(b"\0")
        h.update(len(bits).to_bytes(4, "little"))
        h.update(bits)
    return h.hexdigest()


def layout_revision_for_projection(
    infos: list[dict[str, Any]],
    maps: CachedSourceMaps,
    proj: Any | None,
    *,
    cache_versions: Sequence[int],
    gauge_scope: str | None = None,
    revision_salt: str | None = None,
) -> str | None:
    """Compute layout revision for the projection slice.

    *proj* carries the lens's sources and the client's source weights (``None`` =
    frozen defaults), both of which are part of the revision so a different lens or
    a re-weighting invalidates position caches. An opt-in recipe id and a non-default
    openTSNE iteration budget are encoded as deviations, so the default recipe adds
    no recipe/tsne fields. The optional-coverage digest covers the nonzero-weight
    optional sources' presence over the eligible tracks (see
    :func:`optional_coverage_digest`), so a zero-filled layout forks when those rows
    arrive. The ``genre_full`` recipe encodes its *effective* budget absolutely (see
    the body) so its 250/150 default never aliases an earlier budget's fit/layout
    under the same revision.

    *gauge_scope* is the canonical configured-library scope
    (``services/lens_layout.gauge_scope_for``). It identifies the reference frame the
    served coordinates are aligned into, so every caller that can resolve it must
    pass it — status, the projection route and the prefetch all do, which is what
    keeps their revisions equal. ``None`` leaves the path-derived fallback in charge.
    """
    sources = getattr(proj, "sources", None) or FROZEN_SOURCES
    required = getattr(proj, "required_sources", None) or REQUIRED_SOURCES
    eligible = eligible_paths_for_projection(infos, maps, sources, required)

    recipe_id = getattr(proj, "recipe_id", None)
    recipe = recipe_for(recipe_id)
    # ``None`` = use the recipe default. Use an explicit ``is None`` check, never
    # truthiness: ``tsne_early_exaggeration_iter=0`` (disable early exaggeration)
    # is a real override, and ``0 or recipe.default`` would silently swallow it.
    eff_n_iter = getattr(proj, "tsne_n_iter", None)
    if eff_n_iter is None:
        eff_n_iter = recipe.tsne_n_iter
    eff_early = getattr(proj, "tsne_early_exaggeration_iter", None)
    if eff_early is None:
        eff_early = recipe.tsne_early_exaggeration_iter
    # The genre recipe encodes its *effective* budget absolutely because its
    # default has moved over time and legacy defaults carried no budget fields, so
    # an absolute encoding is what stops the current default from hashing to (and
    # reading) a stale fit/layout. Every other recipe encodes only a deviation,
    # keeping the default recipe's default revision free of tsne fields.
    is_genre = recipe_id == "genre_full"
    tsne_n_enc = eff_n_iter if (is_genre or eff_n_iter != recipe.tsne_n_iter) else None
    tsne_early_enc = (
        eff_early
        if (is_genre or eff_early != recipe.tsne_early_exaggeration_iter)
        else None
    )

    # Encode the weights the gather actually applies, not a raw ``w=`` vector:
    # a weight for a source outside this lens is not an influence. The default
    # combined lens at no override stays ``None`` so its revision is byte-identical
    # to before (and to the pre-weight-cache rows).
    raw_weights = getattr(proj, "source_weights", None)
    effective_weights = effective_source_weights(proj)
    weights = (
        None
        if raw_weights is None and sources == FROZEN_SOURCES
        else effective_weights
    )
    # Only optional sources that actually contribute (nonzero effective weight)
    # participate in the coverage token; a zero-weight block's presence cannot
    # change the projected coordinates.
    optional = tuple(
        s for s in sources
        if s not in required and float(effective_weights.get(s, 0.0)) != 0.0
    )
    coverage_digest = optional_coverage_digest(infos, maps, eligible, optional)
    if sources == HARMONY_SOURCES:
        coverage_digest = harmony_digest(infos, eligible, maps.features)
    elif sources == rhythm_head.SOURCES:
        coverage_digest = rhythm_head.revision(infos, eligible) or coverage_digest
    method = getattr(proj, "method", "hierarchical")
    return compute_layout_revision(
        eligible_paths=eligible,
        cache_versions=tuple(cache_versions),
        weights=weights,
        sources=sources,
        gauge_scope=gauge_scope,
        dims=getattr(proj, "dims", 2),
        recipe_id=recipe_id if recipe_id != "default" else None,
        layout_method=(
            method if method not in (None, "hierarchical") else None
        ),
        tsne_n_iter=tsne_n_enc,
        tsne_early_exaggeration_iter=tsne_early_enc,
        perplexity=getattr(proj, "perplexity", None),
        projection_tuning=projection_tuning_deviations(proj),
        optional_coverage_digest=coverage_digest,
        extra_salt=revision_salt,
    )
