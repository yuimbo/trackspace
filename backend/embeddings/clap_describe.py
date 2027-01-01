"""Zero-shot text descriptions and semantic coordinates in AllMusicCaps space.

The text-audio encoder has no text decoder, so it cannot *generate* a caption token
by token. Two readings are produced instead, both from the same cached embedding:

* **Descriptions** — zero-shot retrieval: encode a flat bank of DJ/electronic phrases
  with the text tower and rank them by cosine to the track. The result is the bank
  phrase the model considers closest, not free text.
* **Coordinates** — project the track onto contrastive axes (``sparse <-> dense``, …).
  Each axis is a difference of the two pole text embeddings; the track's position is
  z-scored against the reference distribution captured below, so the readout is
  "where in this collection" (a percentile and a leaning pole), not an absolute
  cosine that would top out on whichever axis is loudest for the whole library.
  When per-segment vectors are available, phrases and non-structural axes score each
  segment and keep the best, tagged with that segment's centre fraction (``section``);
  the pooled vector is the fallback.

The reference mean/std/reliability per axis are calibrated on AllMusicCaps v6
embeddings (see the parity/calibration note below). ``reliability`` is |Cohen's d| of the best folder-genre
contrast the axis separates; it weights the axis, because pole separation alone
misleads (``dark <-> bright`` has near-identical poles yet separates genres at
d = 2.58). Re-calibrate when the collection changes materially; run
``python -m backend.embeddings.axis_validation --mode validate`` before shipping
axis changes and ``--mode refit`` to inspect live-cache drift (see research.md).
"""

from __future__ import annotations

import logging
import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .linalg_utils import l2_normalize

log = logging.getLogger(__name__)

FACET_GENRE = "Genre"
FACET_MOOD = "Mood"
FACET_DENSITY = "Density"
FACET_MOTION = "Motion"
FACET_TEXTURE = "Texture"
FACET_LOW_END = "Low-end"
FACET_INSTRUMENT = "Instruments"
FACET_VOCAL = "Vocals"
FACET_USE = "Use"
FACET_LIBRARY = "Library"
FACET_CUSTOM = "Custom"


@dataclass(frozen=True)
class Prompt:
    """One candidate phrase and the facet it belongs to."""

    facet: str
    text: str
    cue: tuple[float, str] | None = None


#: The candidate phrases ranked against a track's audio embedding, grouped by facet.
#: Phrased as short captions, matching the audio-caption distribution the
#: AllMusicCaps audio/text encoder was trained on. Articles are written out in full (no "a acid").
FACET_BANK: dict[str, tuple[str, ...]] = {
    FACET_GENRE: (
        "a techno track",
        "a minimal techno track",
        "a deep techno track",
        "a dub techno track",
        "a hypnotic techno track",
        "an acid techno track",
        "a hardgroove techno track",
        "a melodic techno track",
        "a progressive house track",
        "a deep house track",
        "a tech house track",
        "a minimal house track",
        "a melodic house track",
        "an afro house track",
        "an organic house track",
        "a jazzy house track",
        "a loungy house track",
        "a trance track",
        "a psytrance track",
        "a progressive trance track",
        "a breakbeat track",
        "a drum and bass track",
        "a liquid drum and bass track",
        "a jungle track",
        "a dubstep track",
        "a garage track",
        "a UK garage track",
        "an ambient track",
        "a downtempo track",
        "an IDM track",
        "an electro track",
        "a breaks track",
        "a disco track",
        "a funk track",
        "a soul track",
        "a house track",
        "a dub track",
        "a future bass track",
        "an instrumental hip hop beats track",
        "a neo trance track",
        "a classic progressive house track",
    ),
    FACET_MOOD: (
        "a hypnotic track",
        "a driving track",
        "a euphoric track",
        "a dark track",
        "an uplifting track",
        "a melancholic track",
        "a dreamy track",
        "a tense track",
        "a playful track",
        "a meditative track",
        "a stimulating track",
        "a brooding track",
        "an ecstatic track",
        "a sleazy track",
        "a serious track",
        "a sensual track",
        "a claustrophobic track",
        "a triumphant track",
        "a mysterious track",
        "a hopeful track",
        "a jazzy track",
        "a loungy track",
        "a laidback track",
        "a soulful track",
        "a warm track",
        "a cold track",
    ),
    FACET_DENSITY: (
        "a sparse track",
        "a dense track",
        "a stripped-back track",
        "a layered track",
        "a spacious track",
        "a wall-of-sound track",
        "a minimal track",
        "a busy track",
        "a track with lots of negative space",
        "an uncluttered track",
        "a maximal track",
        "a cavernous track",
    ),
    FACET_MOTION: (
        "a rolling track",
        "a four-on-the-floor track",
        "a breakbeat track",
        "a syncopated track",
        "a steady track",
        "a pulsing track",
        "a cyclical track",
        "an evolving track",
        "a restless track",
        "a swung track",
        "a stuttering track",
        "a trance-inducing track",
        "a repetitive track",
        "a shuffling track",
    ),
    FACET_TEXTURE: (
        "a dubby track",
        "a metallic track",
        "a granular track",
        "a warm track",
        "a cold track",
        "a wet track",
        "a dry track",
        "a soft-edged track",
        "an abrasive track",
        "an organic track",
        "a mechanical track",
        "a lo-fi track",
        "a polished track",
        "a hazy track",
        "a crisp track",
    ),
    FACET_LOW_END: (
        "a track with a sub-heavy low-end",
        "a track with a rolling low-end",
        "a track with a reese bass",
        "a track with a plucky bassline",
        "a track with a deep sub-bass",
        "a track with a punchy kick",
        "a track with a warm bass",
        "a track with a growling bass",
        "a track with a clean sub",
        "a track with a distorted bass",
        "a track with a prominent bassline",
        "a track with no bass",
    ),
    FACET_INSTRUMENT: (
        "a track with saxophone",
        "a track with piano",
        "a track with rhodes",
        "a track with strings",
        "a track with brass",
        "a track with a trumpet",
        "a track with flute",
        "a track with acoustic guitar",
        "a track with electric guitar",
        "a track with distorted guitars",
        "a track with a bass guitar",
        "a track with synth pads",
        "a track with arpeggiated synths",
        "a track with a synth lead",
        "a track with a drum machine",
        "a track with live drums",
        "a track with organ",
        "a track with a harp",
        "a track with a marimba",
        "a track with a bell melody",
    ),
    FACET_VOCAL: (
        "an instrumental track",
        "a track with a talking voice",
        "a track with spoken word",
        "a track with a narration",
        "a track with a vocal sample",
        "a track with a sung topline",
        "a track with female vocals",
        "a track with male vocals",
        "a track with chanted vocals",
        "a track with chopped vocals",
        "a track with wordless vocals",
        "a track with a choir",
    ),
    FACET_USE: (
        "a warm-up track",
        "a peak-time track",
        "a closing track",
        "an afterhours track",
        "a DJ tool",
        "an intro track",
        "a build-up track",
        "a track with a breakdown",
        "a track that drops hard",
        "an ambient interlude",
        "a set opener",
        "a set closer",
        "a lounge track",
        "a background track",
    ),
}

# Additional audible cues and their share of the unit-vector blend.
# Keys use display text so unrelated custom prompts pass through verbatim.
_DESCRIPTION_CUES: dict[str, tuple[float, str]] = {
    "a techno track": (0.5, "a pounding four-on-the-floor kick"),
    "a dub techno track": (0.5, "echoing chords over a steady kick"),
    "a deep house track": (0.5, "warm chords over a smooth house groove"),
    "a breakbeat track": (0.5, "syncopated drum breaks"),
    "a drum and bass track": (0.5, "fast rolling breaks and sub bass"),
    "an ambient track": (0.5, "slowly shifting atmospheric layers"),
    "a dub track": (0.5, "deep bass and echo effects"),
    "a trance track": (0.5, "soaring synth melodies"),
    "a psytrance track": (0.5, "rapid rolling bass and psychedelic effects"),
    "a UK garage track": (0.5, "shuffled two-step drums"),
    "a dubstep track": (0.5, "half-time drums and wobbling bass"),
    "a tech house track": (0.5, "a grooving bassline and crisp percussion"),
    "a progressive house track": (0.5, "gradually building synth layers"),
    "a hypnotic track": (1.0, "a mesmerizing pulse"),
    "a driving track": (1.0, "relentless forward motion"),
    "a dark track": (1.0, "an ominous atmosphere"),
    "a dreamy track": (1.0, "a floating, hazy atmosphere"),
    "a tense track": (1.0, "a sense of suspense"),
    "a playful track": (1.0, "a lighthearted bounce"),
    "a meditative track": (1.0, "a feeling of calm"),
    "a brooding track": (1.0, "a heavy, pensive mood"),
    "an uplifting track": (1.0, "a sense of optimism"),
    "a rolling track": (0.25, "a flowing groove"),
    "a four-on-the-floor track": (0.25, "a kick on every beat"),
    "a syncopated track": (0.25, "accents between the beats"),
    "a swung track": (0.25, "uneven rhythmic subdivisions"),
    "a shuffling track": (0.25, "a lilting shuffle rhythm"),
    "a steady track": (0.25, "a regular pulse"),
    "a stuttering track": (0.25, "rapid broken repetitions"),
    "a track with a reese bass": (0.25, "detuned buzzing bass layers"),
    "a track with a punchy kick": (0.25, "a sharp low drum attack"),
    "a track with a deep sub-bass": (0.25, "a low rumbling foundation"),
    "a track with a plucky bassline": (0.25, "short sharply articulated bass notes"),
    "a track with a growling bass": (0.25, "a rough snarling low register"),
    "a track with rhodes": (0.5, "bell-like electric piano chords"),
    "a track with synth pads": (0.5, "sustained synthesizer chords"),
    "a track with arpeggiated synths": (0.5, "rapid repeating note patterns"),
    "a track with a drum machine": (0.5, "programmed percussion"),
    "a track with strings": (0.5, "sustained bowed tones"),
    "a track with a trumpet": (0.5, "a brassy lead melody"),
    "a warm-up track": (0.25, "a gradually building groove"),
    "a peak-time track": (0.25, "an intense dancefloor climax"),
    "an afterhours track": (0.25, "a late-night atmosphere"),
    "an intro track": (0.25, "a gradual opening"),
    "a build-up track": (0.25, "rising tension"),
    "a closing track": (0.25, "a sense of resolution"),
}


#: The flat phrase bank the Describe tab ranks, in facet order. A phrase that
#: belongs to two facets (``a breakbeat track`` is genre and motion) is kept once,
#: under its first facet, so the flat list never shows the same term twice.
def _flat_bank(facet_bank: dict[str, tuple[str, ...]]) -> tuple[Prompt, ...]:
    seen: set[str] = set()
    out: list[Prompt] = []
    for facet, texts in facet_bank.items():
        for text in texts:
            if text in seen:
                continue
            seen.add(text)
            out.append(Prompt(facet, text, _DESCRIPTION_CUES.get(text)))
    return tuple(out)


PROMPT_BANK: tuple[Prompt, ...] = _flat_bank(FACET_BANK)


def cluster_name_candidates(result: Any, limit: int = 256) -> tuple[str, ...]:
    """Atomic style labels from a clustering result's level names, deduplicated.

    Cluster names are joined with ``" / "`` (e.g. ``"Deep House / House"``); each
    part is a library style label, so splitting them keeps the candidates usable as
    short search terms. Generic ``"Cluster N"`` fallbacks are skipped.
    """
    if result is None:
        return ()
    out: list[str] = []
    seen: set[str] = set()
    for level in getattr(result, "levels", ()):
        for raw in getattr(level, "names", {}).values():
            for part in str(raw).split(" / "):
                text = part.strip()
                if not text:
                    continue
                lowered = text.casefold()
                if lowered in seen:
                    continue
                if lowered.startswith("cluster ") and lowered[8:].isdigit():
                    continue
                seen.add(lowered)
                out.append(text)
                if len(out) >= limit:
                    return tuple(out)
    return tuple(out)


def merge_prompts(
    base: Sequence[Prompt],
    *,
    library_names: Iterable[str] = (),
    custom_phrases: Iterable[str] = (),
) -> tuple[Prompt, ...]:
    """Combine the built-in bank with library labels and user phrases.

    The base bank keeps its cues and order; library labels are ranked under
    ``Library`` and user-supplied phrases under ``Custom``. Duplicates are dropped
    case-insensitively, so adding a library style or custom phrase that already
    exists never changes the matrix shape for that term.
    """
    out: list[Prompt] = []
    seen: set[str] = set()
    for prompt in base:
        key = prompt.text.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(prompt)

    def extend(facet: str, texts: Iterable[str]) -> None:
        for raw in texts:
            if not isinstance(raw, str):
                continue
            text = raw.strip()
            if not text:
                continue
            key = text.casefold()
            if key in seen:
                continue
            seen.add(key)
            out.append(Prompt(facet, text))

    extend(FACET_LIBRARY, library_names)
    extend(FACET_CUSTOM, custom_phrases)
    return tuple(out)


@dataclass(frozen=True)
class Axis:
    """One contrastive semantic axis, calibrated on the development library.

    ``pos`` / ``neg`` are the pole captions. ``mean`` / ``std`` are the reference
    distribution of the track projection onto the axis direction, so a track can be
    placed by percentile. ``reliability`` is |Cohen's d| of the best folder-genre
    contrast the axis separates, used to weight the axis. ``category`` groups axes
    in the Mood-axis picker.
    """

    pos: str
    neg: str
    mean: float
    std: float
    reliability: float
    category: str = "Mood"
    captions: tuple[str, str] | None = None

    @property
    def label(self) -> str:
        return f"{self.pos} <-> {self.neg}"


#: Reference distribution fitted on AllMusicCaps v6 pooled embeddings of the
#: 499-track / 21-genre evaluation cohort (`data/genre-space/first/cohort.json`).
#: ``mean`` / ``std`` are the projection distribution; ``reliability`` is the
#: max pairwise |Cohen's d| across folders. Re-fit when the model or collection
#: changes materially; do not mix CLAP and AllMusicCaps calibration constants.
AXES: tuple[Axis, ...] = (
    Axis("sparse", "dense", mean=0.0078, std=0.0740, reliability=3.819, category="Density"),
    Axis(
        "hypnotic", "attention-grabbing", mean=0.18405, std=0.12033, reliability=3.694,
        category="Structure",
        captions=(
            "A hypnotic groove draws the listener into a trance.",
            "Attention-grabbing accents keep interrupting the groove.",
        ),
    ),
    Axis("repetitive", "evolving", mean=0.0251, std=0.1098, reliability=1.831, category="Structure"),
    Axis(
        "dark", "bright", mean=0.16397, std=0.14952, reliability=5.007,
        category="Timbre",
        captions=(
            "The mix sounds dark with subdued treble.",
            "The mix sounds bright with prominent treble.",
        ),
    ),
    Axis(
        "dry", "spacious", mean=-0.09299, std=0.07856, reliability=3.066,
        category="Timbre",
        captions=(
            "Dry close-up sounds decay quickly.",
            "Spacious sounds trail off in long reverberant echoes.",
        ),
    ),
    Axis("mechanical", "organic", mean=-0.0756, std=0.1122, reliability=6.182, category="Timbre"),
    Axis("restrained", "explosive", mean=0.1042, std=0.1269, reliability=4.408, category="Energy"),
    Axis(
        "beatless", "beat-driven", mean=-0.03352, std=0.13522, reliability=4.961,
        category="Energy",
        captions=(
            "Beatless music drifts freely without a regular pulse.",
            "A strong steady drum beat drives the music.",
        ),
    ),
    Axis(
        "meditative", "stimulating", mean=0.10353, std=0.1509, reliability=4.572,
        category="Mood",
        captions=(
            "The music feels meditative and calming.",
            "The music feels stimulating and exciting.",
        ),
    ),
    Axis(
        "instrumental", "vocal-driven", mean=-0.02, std=0.10079, reliability=4.076,
        category="Voice",
        captions=(
            "Instruments carry the melody in an instrumental arrangement.",
            "A prominent singing voice carries the melody.",
        ),
    ),
    Axis("melancholic", "euphoric", mean=-0.18351, std=0.11963, reliability=5.200, category="Mood"),
    Axis(
        "smooth", "punchy", mean=0.03689, std=0.13214, reliability=4.439,
        category="Timbre",
        captions=(
            "The sounds have smooth, rounded attacks.",
            "The sounds have punchy, percussive attacks.",
        ),
    ),
    Axis("static", "constantly changing", mean=0.0989, std=0.0685, reliability=1.231, category="Structure"),
    Axis("minimal", "ornate", mean=0.0747, std=0.0897, reliability=3.621, category="Density"),
    Axis("warm", "cold", mean=-0.1004, std=0.1197, reliability=3.480, category="Mood"),
    Axis(
        "jazzy", "electronic", mean=-0.24205, std=0.09914, reliability=3.467,
        category="Timbre",
        captions=(
            "The music features jazzy chords and improvised playing.",
            "The music features electronic synths and programmed beats.",
        ),
    ),
    Axis("loungy", "energetic", mean=0.07731, std=0.16958, reliability=4.928, category="Energy"),
    Axis(
        "steady", "drop-heavy", mean=0.00804, std=0.12176, reliability=3.613,
        category="Structure",
        captions=(
            "A steady groove runs uninterrupted.",
            "Dramatic buildups lead into heavy drops.",
        ),
    ),
    Axis(
        "straight", "syncopated", mean=-0.00614, std=0.09743, reliability=3.427,
        category="Structure",
        captions=(
            "A straight four-on-the-floor kick marks every beat.",
            "Syncopated breakbeats accent the offbeats.",
        ),
    ),
    Axis(
        "percussive", "melodic", mean=-0.00312, std=0.11934, reliability=3.339,
        category="Density",
        captions=(
            "Percussion and drums dominate the arrangement.",
            "Prominent melodic hooks dominate the arrangement.",
        ),
    ),
    Axis(
        "bass-led", "top-heavy", mean=0.12012, std=0.11837, reliability=4.805,
        category="Energy",
        captions=(
            "Deep sub bass dominates the mix.",
            "Bright high percussion dominates the mix.",
        ),
    ),
    Axis(
        "open", "saturated", mean=0.03218, std=0.08792, reliability=5.059,
        category="Density",
        captions=(
            "A clean open mix leaves room between sounds.",
            "A saturated wall of sound fills the mix.",
        ),
    ),
    Axis(
        "drums", "pads", mean=-0.12159, std=0.12015, reliability=3.396,
        category="Density",
        captions=(
            "Short rhythmic drum hits fill the arrangement.",
            "Long sustained synth pads fill the arrangement.",
        ),
    ),
    Axis(
        "warm-up", "peak-time", mean=0.17509, std=0.14287, reliability=3.397,
        category="Energy",
        captions=(
            "A gentle warm-up groove opens the DJ set.",
            "A peak-time dancefloor anthem hits with full force.",
        ),
    ),
    Axis(
        "tense", "resolved", mean=0.05035, std=0.09099, reliability=3.26,
        category="Mood",
        captions=(
            "Dissonant chords create mounting tension.",
            "Consonant chords bring a sense of resolution.",
        ),
    ),
    Axis(
        "serious", "playful", mean=-0.06241, std=0.10491, reliability=2.792,
        category="Mood",
        captions=(
            "The mood is serious and solemn.",
            "The mood is playful and cheeky.",
        ),
    ),
    Axis(
        "spoken", "sung", mean=0.00904, std=0.10503, reliability=4.995,
        category="Voice",
        captions=(
            "Spoken words and talking carry the track.",
            "A singer carries a tuneful vocal melody.",
        ),
    ),
    Axis(
        "sampled", "live vocals", mean=0.19502, std=0.11288, reliability=2.583,
        category="Voice",
        captions=(
            "Short chopped vocal samples repeat rhythmically.",
            "A live singer performs full vocal phrases.",
        ),
    ),
    Axis(
        "solo", "choral", mean=-0.00485, std=0.10361, reliability=5.084,
        category="Voice",
        captions=(
            "One solo voice sings alone.",
            "Many voices sing together in a choir.",
        ),
    ),
    Axis(
        "wordless", "lyrical", mean=0.16607, std=0.0801, reliability=2.87,
        category="Voice",
        captions=(
            "Wordless humming and vocal sounds.",
            "Clear lyrics tell a story.",
        ),
    ),
)


# Keep short UI labels and suggestion payloads stable. These paired captions
# isolate melody and groove, and must be calibrated together with AXES.
_MOOD_CAPTIONS = {
    "melancholic": "The melody has a sad, wistful and melancholic feel.",
    "euphoric": "The melody has a joyful, uplifting and euphoric feel.",
    "loungy": "The music has a relaxed, laid-back lounge groove.",
    "energetic": "The music has a driving, high-energy groove.",
}


def pole_caption(pole: str) -> str:
    return _MOOD_CAPTIONS.get(pole, f"{pole} music")


def description_caption(prompt: Prompt) -> str:
    """Use the same mood cues for ranking while retaining clickable bank text."""
    if prompt.facet == FACET_MOOD:
        name = prompt.text.removeprefix("a ").removeprefix("an ").removesuffix(" track")
        return _MOOD_CAPTIONS.get(name, prompt.text)
    return prompt.text


def _caption_checkpoint_identity() -> str:
    """Identity of the loaded caption text tower (lazily imports AllMusicCaps)."""
    from . import allmusiccaps

    return allmusiccaps.text_checkpoint_identity()


class CaptionEmbeddingCache:
    """Bounded LRU of unit-normalised caption embeddings keyed by checkpoint + text.

    A caption's embedding depends on the string handed to the text tower and on the
    loaded text checkpoint, so editing library/custom phrases can reuse every
    unchanged caption's vector while a reloaded/swapped checkpoint never serves rows
    from the old tower. Changing identity clears resident vectors (and resets the
    expected dimension); encoder failures are never cached. The lock is held across
    the encoder call so concurrent requests never encode the same caption twice.
    """

    def __init__(self, max_entries: int = 1024) -> None:
        self._max_entries = max(1, int(max_entries))
        self._vectors: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        self._identity: str | None = None
        self._dim: int | None = None
        self._lock = threading.Lock()

    def checkpoint_identity(self) -> str:
        """Current text-checkpoint identity used as the cache-key prefix."""
        return _caption_checkpoint_identity()

    def vector(
        self,
        caption: str,
        embed_fn: Callable[[list[str]], np.ndarray | None],
    ) -> np.ndarray | None:
        """Unit-normalised embedding for one caption, or ``None`` if unavailable."""
        mat = self.matrix([caption], embed_fn)
        if mat is None or mat.shape[0] != 1:
            return None
        return mat[0]

    def matrix(
        self,
        captions: Sequence[str],
        embed_fn: Callable[[list[str]], np.ndarray | None],
    ) -> np.ndarray | None:
        """Unit-normalised rows aligned with *captions*, or ``None`` if unavailable."""
        identity = self.checkpoint_identity()
        with self._lock:
            if identity != self._identity:
                # A different text checkpoint/version: drop rows from the old tower.
                self._vectors.clear()
                self._dim = None
                self._identity = identity
            rows_by_text: dict[str, np.ndarray] = {}
            missing: list[str] = []
            for text in dict.fromkeys(captions):
                key = (identity, text)
                row = self._vectors.get(key)
                if row is not None:
                    self._vectors.move_to_end(key)
                    rows_by_text[text] = row
                else:
                    missing.append(text)
            if missing:
                vecs = embed_fn(missing)
                if vecs is None:
                    return None
                mat = np.asarray(vecs, dtype=np.float32)
                if mat.ndim != 2 or mat.shape[0] != len(missing):
                    log.warning(
                        "AllMusicCaps caption encoder returned %s rows for %d captions; "
                        "disabling describe",
                        mat.shape,
                        len(missing),
                    )
                    return None
                if mat.shape[1] == 0:
                    return None
                if self._dim is not None and mat.shape[1] != self._dim:
                    log.warning(
                        "AllMusicCaps caption encoder changed dimension from %d to %d; "
                        "disabling describe",
                        self._dim,
                        mat.shape[1],
                    )
                    return None
                mat = l2_normalize(mat)
                self._dim = mat.shape[1]
                for text, row in zip(missing, mat):
                    key = (identity, text)
                    rows_by_text[text] = row
                    self._vectors[key] = row
                    self._vectors.move_to_end(key)
                while len(self._vectors) > self._max_entries:
                    self._vectors.popitem(last=False)
            if not captions:
                return np.zeros((0, self._dim or 0), dtype=np.float32)
            return np.stack([rows_by_text[text] for text in captions])


class PromptBank:
    """The phrase bank plus its lazily-built, process-lifetime text-embedding matrix.

    Encoding the bank is one batched text forward pass and the result is a property of
    the bank + loaded checkpoint, so it is built at most once per checkpoint identity.
    *embed_fn* is injected (``allmusiccaps.generate_text_embeddings``) to keep the bank
    testable. Captions are encoded through a shared :class:`CaptionEmbeddingCache` when
    one is supplied, so edits to a nearby bank reuse the unchanged captions' vectors
    and a checkpoint swap rebuilds both the caption rows and this assembled matrix.
    """

    def __init__(
        self,
        prompts: Sequence[Prompt] = PROMPT_BANK,
        *,
        caption_cache: CaptionEmbeddingCache | None = None,
    ) -> None:
        self.prompts: tuple[Prompt, ...] = tuple(prompts)
        self._lock = threading.Lock()
        self._matrix: np.ndarray | None = None
        self._matrix_identity: str | None = None
        self._caption_cache = caption_cache or CaptionEmbeddingCache()

    def matrix(self, embed_fn: Callable[[list[str]], np.ndarray | None]) -> np.ndarray | None:
        """Unit-normalised text matrix ``(len(prompts), dim)``, or ``None`` if unavailable."""
        identity = self._caption_cache.checkpoint_identity()
        if self._matrix is not None and self._matrix_identity == identity:
            return self._matrix
        with self._lock:
            identity = self._caption_cache.checkpoint_identity()
            if self._matrix is not None and self._matrix_identity == identity:
                return self._matrix
            texts = [description_caption(p) for p in self.prompts]
            blends = []
            for index, prompt in enumerate(self.prompts):
                cue = prompt.cue
                if cue is None:
                    continue
                weight, detail = cue
                caption = f"{prompt.text}, featuring {detail}"
                if weight == 1:
                    texts[index] = caption
                else:
                    blends.append((index, len(texts), weight))
                    texts.append(caption)
            mat = self._caption_cache.matrix(texts, embed_fn)
            if mat is None:
                return None
            if mat.shape[0] != len(texts):
                log.warning(
                    "AllMusicCaps prompt bank assembled %s rows for %d prompts; disabling describe",
                    mat.shape,
                    len(texts),
                )
                return None
            for index, extra, weight in blends:
                mat[index] = (1 - weight) * mat[index] + weight * mat[extra]
            self._matrix = l2_normalize(mat[:len(self.prompts)])
            self._matrix_identity = identity
        return self._matrix


class PromptBankCache:
    """Bounded process-lifetime cache of prompt banks plus per-caption embeddings.

    Assembled matrices are keyed by the exact prompt tuple (LRU bounded by
    *max_entries*, rebuilt when the text-checkpoint identity changes), while text
    embeddings are keyed by checkpoint identity + exact caption string in a
    shared :class:`CaptionEmbeddingCache` (LRU bounded by *max_captions*). Adding or
    removing library labels or custom phrases therefore encodes only the captions not
    already cached, and only unit-normalised rows then get blended per prompt.
    """

    def __init__(
        self,
        base: PromptBank | None = None,
        max_entries: int = 16,
        max_captions: int = 1024,
        *,
        caption_cache: CaptionEmbeddingCache | None = None,
    ) -> None:
        self._max_entries = max(1, int(max_entries))
        self._captions = caption_cache or CaptionEmbeddingCache(max_captions)
        self._banks: OrderedDict[tuple[Prompt, ...], PromptBank] = OrderedDict()
        if base is not None:
            base._caption_cache = self._captions
            self._banks[tuple(base.prompts)] = base
        self._lock = threading.Lock()

    @property
    def caption_cache(self) -> CaptionEmbeddingCache:
        return self._captions

    def bank(self, prompts: Sequence[Prompt]) -> PromptBank:
        key = tuple(prompts)
        with self._lock:
            existing = self._banks.get(key)
            if existing is not None:
                self._banks.move_to_end(key)
                return existing
            bank = PromptBank(key, caption_cache=self._captions)
            self._banks[key] = bank
            while len(self._banks) > self._max_entries:
                self._banks.popitem(last=False)
            return bank

    def matrix(
        self,
        prompts: Sequence[Prompt],
        embed_fn: Callable[[list[str]], np.ndarray | None],
    ) -> np.ndarray | None:
        return self.bank(prompts).matrix(embed_fn)


_OFFLINE_CAPTION_CACHE: CaptionEmbeddingCache | None = None
_OFFLINE_CAPTION_CACHE_LOCK = threading.Lock()


def offline_caption_cache() -> CaptionEmbeddingCache:
    """Lazily created per-process caption cache for offline axis callers."""
    global _OFFLINE_CAPTION_CACHE
    if _OFFLINE_CAPTION_CACHE is None:
        with _OFFLINE_CAPTION_CACHE_LOCK:
            if _OFFLINE_CAPTION_CACHE is None:
                _OFFLINE_CAPTION_CACHE = CaptionEmbeddingCache()
    return _OFFLINE_CAPTION_CACHE


class AxisDirections:
    """Unit direction per axis, from the two pole text embeddings (cached).

    Pole captions resolve through a shared :class:`CaptionEmbeddingCache` when one
    is supplied, so overlapping axis captions and search queries reuse unit rows
    instead of re-running the text tower; directions rebuild if the text-checkpoint
    identity changes.
    """

    def __init__(
        self,
        axes: Sequence[Axis] = AXES,
        *,
        caption_cache: CaptionEmbeddingCache | None = None,
    ) -> None:
        self.axes: tuple[Axis, ...] = tuple(axes)
        self._lock = threading.Lock()
        self._directions: np.ndarray | None = None
        self._directions_identity: str | None = None
        self._caption_cache = caption_cache or CaptionEmbeddingCache()

    @property
    def caption_cache(self) -> CaptionEmbeddingCache:
        return self._caption_cache

    def directions(self, embed_fn: Callable[[list[str]], np.ndarray | None]) -> np.ndarray | None:
        """Unit axis matrix ``(len(axes), dim)``, or ``None`` if unavailable."""
        identity = self._caption_cache.checkpoint_identity()
        if self._directions is not None and self._directions_identity == identity:
            return self._directions
        with self._lock:
            identity = self._caption_cache.checkpoint_identity()
            if self._directions is not None and self._directions_identity == identity:
                return self._directions
            poles = [a.captions[0] if a.captions else pole_caption(a.pos) for a in self.axes] + [
                a.captions[1] if a.captions else pole_caption(a.neg) for a in self.axes
            ]
            mat = self._caption_cache.matrix(poles, embed_fn)
            if mat is None:
                return None
            if mat.shape[0] != 2 * len(self.axes):
                return None
            pos, neg = mat[: len(self.axes)], mat[len(self.axes) :]
            diff = pos - neg
            norms = np.linalg.norm(diff, axis=-1, keepdims=True)
            np.maximum(norms, 1e-9, out=norms)
            self._directions = diff / norms
            self._directions_identity = identity
        return self._directions


def centroid_vector(vectors: Sequence[np.ndarray]) -> np.ndarray | None:
    """Mean direction of *vectors* (each L2-normalised first), or ``None``.

    Used for a selected-tracks description: averaging unit directions keeps a
    single long/loud track from dominating the set's centroid the way averaging
    unnormalised segment means would.
    """
    rows: list[np.ndarray] = []
    for vec in vectors:
        a = np.asarray(vec, dtype=np.float32).reshape(-1)
        if a.size and np.all(np.isfinite(a)):
            rows.append(a)
    if not rows:
        return None
    mat = l2_normalize(np.stack(rows))
    return l2_normalize(mat.mean(axis=0, keepdims=True))[0]


def usable_segments(
    segments: Any,
    positions: Any,
    dim: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Unit-normalised per-segment vectors and section fractions, or ``None``.

    Each row is one segment. Rows with non-finite/zero vectors, or a non-finite
    position when a matching position array is supplied, are absent and dropped
    (matching the search index). Positions are NaN when not supplied, so a
    localized score can win without a section tag.
    """
    if segments is None:
        return None
    try:
        mat = np.asarray(segments, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if mat.ndim == 1:
        if mat.size == 0 or mat.size % dim:
            return None
        mat = mat.reshape(-1, dim)
    if mat.ndim != 2 or mat.shape[1] != dim or mat.shape[0] == 0:
        return None
    pos = np.full(mat.shape[0], np.nan, dtype=np.float32)
    positions_supplied = False
    if positions is not None:
        try:
            p = np.asarray(positions, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError):
            p = np.empty(0, dtype=np.float32)
        if p.size == mat.shape[0]:
            pos = p
            positions_supplied = True
    norms = np.linalg.norm(mat, axis=1)
    keep = np.isfinite(norms) & (norms > 0)
    if positions_supplied:
        keep &= np.isfinite(pos)
    if not keep.any():
        return None
    return l2_normalize(mat[keep]), pos[keep]


def rank_descriptions(
    audio_vec: np.ndarray,
    matrix: np.ndarray,
    prompts: Sequence[Prompt] = PROMPT_BANK,
    limit: int = 8,
    segments: Any = None,
    positions: Any = None,
) -> list[dict[str, Any]]:
    """Rank *prompts* by cosine similarity, descending.

    With cached *segments* (and optional *positions*) each phrase scores on the
    track's best-matching segment and carries that segment's centre fraction as
    ``section``; without usable segments it falls back to *audio_vec* (the pooled
    three-segment mean) with ``section`` ``None``. Both sides are L2-normalised, so
    the dot product is the cosine. The sort is stable, so equal scores keep their
    bank order.
    """
    prompts = tuple(prompts)
    a = l2_normalize(np.asarray(audio_vec, dtype=np.float32).reshape(1, -1))[0]
    mat = np.asarray(matrix, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[0] != len(prompts) or mat.shape[1] != a.size:
        return []
    mat = l2_normalize(mat)
    stacked = usable_segments(segments, positions, a.size)
    if stacked is not None:
        seg_mat, seg_pos = stacked
        seg_sims = mat @ seg_mat.T
        best_seg = np.argmax(seg_sims, axis=1)
        sims = seg_sims[np.arange(len(prompts)), best_seg]
        sections: list[float | None] = [
            float(p) if math.isfinite(float(p)) else None for p in seg_pos[best_seg]
        ]
    else:
        sims = mat @ a
        sections = [None] * len(prompts)
    order = np.argsort(-sims, kind="stable")
    out: list[dict[str, Any]] = []
    for i in order[: max(0, limit)]:
        idx = int(i)
        out.append(
            {
                "text": prompts[idx].text,
                "facet": prompts[idx].facet,
                "score": float(sims[idx]),
                "section": sections[idx],
            }
        )
    return out


# Columns follow the positive (left/down) poles. Three excerpts can show
# long-range drift or two transitions, including a return to the first sound.
TEMPORAL_POLES = ("repetitive", "static")


def segment_zscores(segments: np.ndarray) -> np.ndarray:
    """Reference-standardized stability for batches of three chronological excerpts."""
    rows = np.asarray(segments, dtype=np.float32)
    norms = np.linalg.norm(rows, axis=2, keepdims=True)
    valid = np.all(np.isfinite(norms) & (norms > 0), axis=(1, 2))
    first, middle, last = (rows[valid] / norms[valid]).transpose(1, 0, 2)
    endpoints = np.sum(first * last, axis=1)
    closest = np.maximum(np.sum(first * middle, axis=1), np.sum(middle * last, axis=1))
    distances = 1 - np.column_stack((endpoints, closest))
    # Compress the long tail before fitting the normal CDF on the 499-track cohort.
    change = np.log1p(100 * np.maximum(distances, 0))
    result = np.full((len(rows), 2), np.nan, dtype=np.float32)
    result[valid] = ([2.14758, 2.09876] - change) / [1.00443, 0.98018]
    return result


def track_stability(fps, segments, dim: int) -> np.ndarray:
    """Missing or incomplete stacks leave a NaN for the pooled text fallback."""
    scores = np.full((len(fps), 2), np.nan, dtype=np.float32)
    indices = []
    rows = []
    for i, fp in enumerate(fps):
        stack = segments.get(fp)
        if stack is not None and stack.shape in ((3, dim), (3 * dim,)):
            indices.append(i)
            rows.append(stack.reshape(3, dim))
    for start in range(0, len(rows), 512):
        batch = slice(start, start + 512)
        scores[indices[batch]] = segment_zscores(np.stack(rows[batch]))
    return scores


def coordinates(
    audio_vec: np.ndarray,
    directions: np.ndarray,
    axes: Sequence[Axis] = AXES,
    limit: int = 6,
    stability: np.ndarray | None = None,
    segments: Any = None,
    positions: Any = None,
) -> list[dict[str, Any]]:
    """Place a track on each axis, strongest (``|z| * reliability``) first.

    With cached *segments* (and optional *positions*) each non-structural axis takes
    the track's most extreme segment by ``|z|`` and tags the result with that
    segment's centre fraction as ``section``; the pooled vector remains the fallback
    when segments are unavailable. Structural temporal poles (repetitive/static) are
    already derived across segments from *stability* and stay whole-track. The
    percentile is the reference-distribution CDF at the winning z-score, so the
    readout reads "higher than 97 % of the reference library", and *pole* is the side
    of the axis the result leans to. Axes are weighted by their genre reliability so
    a non-discriminative axis (beatless vs beat-driven for an all-electronic
    collection) does not crowd out the ones that carry information.
    """
    axes = tuple(axes)
    a = l2_normalize(np.asarray(audio_vec, dtype=np.float32).reshape(1, -1))[0]
    dirs = np.asarray(directions, dtype=np.float32)
    if dirs.ndim != 2 or dirs.shape[0] != len(axes) or dirs.shape[1] != a.size:
        return []
    proj = dirs @ a
    means = np.array([ax.mean for ax in axes], dtype=np.float32)
    stds = np.maximum(np.array([ax.std for ax in axes], dtype=np.float32), 1e-9)
    zs = (proj - means) / stds
    sections: list[float | None] = [None] * len(axes)
    stacked = usable_segments(segments, positions, a.size)
    if stacked is not None:
        seg_mat, seg_pos = stacked
        seg_zs = (seg_mat @ dirs.T - means) / stds
        for i, axis in enumerate(axes):
            if axis.pos in TEMPORAL_POLES:
                continue
            column = seg_zs[:, i]
            if not np.all(np.isfinite(column)):
                continue
            best = int(np.argmax(np.abs(column)))
            zs[i] = column[best]
            p = float(seg_pos[best])
            sections[i] = p if math.isfinite(p) else None
    if stability is not None:
        for i, axis in enumerate(axes):
            if axis.pos in TEMPORAL_POLES:
                value = stability[TEMPORAL_POLES.index(axis.pos)]
                if np.isfinite(value):
                    zs[i] = value
                    sections[i] = None
    # Normal CDF, so the percentile is continuous and needs no library scan.
    pct = np.array(
        [0.5 * (1.0 + math.erf(float(z) / math.sqrt(2.0))) for z in zs],
        dtype=np.float32,
    )
    weight = np.abs(zs) * np.array([ax.reliability for ax in axes], dtype=np.float32)
    order = np.argsort(-weight, kind="stable")
    out: list[dict[str, Any]] = []
    for i in order[: max(0, limit)]:
        idx = int(i)
        ax = axes[idx]
        out.append(
            {
                "axis": ax.label,
                "pos": ax.pos,
                "neg": ax.neg,
                "pole": ax.pos if pct[idx] >= 0.5 else ax.neg,
                "z": float(zs[idx]),
                "percentile": float(pct[idx]),
                "reliability": float(ax.reliability),
                "section": sections[idx],
            }
        )
    return out
