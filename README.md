# Trackspace

**Map your music library by how it sounds — then organise it in place.**

Trackspace turns a folder of MP3s into an interactive 2D/3D map of your music: genre,
timbre, mood, rhythm, key and tempo decide where each track lands. Explore clusters,
search by sound, find similar tracks, tag and move files — personal tags are stored as
private ID3 frames (`TXXX:trackspace:*`) directly in the MP3s, so your organisation
travels with your music. Everything runs locally.

![Trackspace — Camelot wheel lens, tracks coloured by key](screenshots/hero.png)

## Quick start

**Prerequisites:** Python 3.10+, Node 20+, and Chromaprint (`fpcalc`):

```bash
brew install chromaprint               # macOS
sudo apt install libchromaprint-tools  # Debian/Ubuntu
```

```bash
# 1. Python dependencies
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Build the frontend
(cd frontend && npm install && npm run build)

# 3. Point it at your music
python -m backend.app /path/to/your/music --trust-remote-code --allow-download
```

Open <http://127.0.0.1:5111>. Add more folders with **+** in the Folders sidebar; roots
persist in `data/roots.json`. Analysis runs in the background and the map fills in as
embeddings arrive.

The first run downloads the MAEST checkpoint, AllMusicCaps (~2.4 GB) and MERT (~2.5 GB)
weights. Drop `--allow-download` to stay local-only and skip the MERT download.

**Dev mode (hot reload):**

```bash
cd frontend
ROOT=/path/to/your/music npm run dev:all   # http://localhost:5173
```

`dev:all` passes `--trust-remote-code` automatically; prefix it with
`MERT_ALLOW_DOWNLOAD=1` once to fetch MERT weights. Production serves the prebuilt
`frontend/dist/` — re-run `npm run build` after editing `frontend/src/`. NVIDIA CUDA
setup lives in `requirements-cuda.txt`.

## What you can do

- **Explore musical maps** — switch lenses with `E`: Genre (default), Timbre, Rhythm,
  Mood, Mood axes, Harmony, Camelot wheel, Tagging and Tempo spiral; toggle 3-D with `3`.
- **Organise without leaving the map** — drag tag axes, batch-edit a selection, move
  files between folders. Personal tags are written into the MP3s (`TXXX:trackspace:*`).
- **Search by sound or text** — one box for title/artist/folder and descriptions like
  "warm dub techno".
- **Find similar & describe** — nearest / anti-tracks and phrase descriptions for a
  track or selection.
- **Sort an unsorted folder** — train the folder head on your own folder structure,
  then review and apply an undoable move plan (or imprint an external folder).
- **Listen while you browse** — hover preview (drop/break/intro sections) and a
  selection playlist.
- Press `F1` for the full shortcut overlay.

![Tempo spiral lens](screenshots/tempo-spiral.png)

## How it works

```
scan → fingerprint → features, rhythm, structure
     → MAEST (genre) · AllMusicCaps (sound + text) · MERT (timbre, mood, …)
     → weighted vectors → t-SNE map + Leiden clusters
```

Analysis only reads your audio. Files are written only when you save tags or apply
moves. Caches live in `data/` (override with `TRACKSPACE_DATA_DIR`); embeddings and
queries never leave your machine.

**Flags:** `--trust-remote-code` enables MERT's pinned modeling code (required for the
Timbre, Rhythm, Mood, Harmony and Tagging lenses); `--allow-download` lets it fetch
uncached MERT weights; `--no-mert` disables MERT; `--no-genre-full` disables the
genre-full blocks (the legacy Combined map becomes the default); `--no-maest` /
`--no-clap` skip eager model loads; `-p/--port` and `--host` set the bind address.
Run `python -m backend.app --help` for everything.

## Docs

- `AGENTS.md` — contributor entry point and core invariants.
- `architecture.md` — structure, frontend MVC, backend packages, HTTP API.
- `ui_conventions.md` — interaction rules: canvas, tags, folders, hotkeys.
- `design-system.md` / `design-patterns.md` — visual system and shared interaction patterns.
- `audio_pipeline.md` — fingerprinting → embeddings → projection → clustering.
- `musical-lenses.md` — musical lenses and source mapping.
- `research.md` — Genre lens details, layout evaluation and the offline genre benchmark.
- `layout-evaluation.md` — offline eval map catalogue, CLI, gallery and benchmarks.
- `TODO.md` — roadmap and deferred work.

## Notes

Personal, local-only project: no authentication, single user, MP3-focused. Model weights
are non-commercial: `maest-infer` is AGPL, AllMusicCaps is CC BY-NC-SA 4.0 and MERT is
CC BY-NC 4.0 — check the licences before redistributing.
