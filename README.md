# Trackspace

**Map your music library by how it sounds — then organise it in place.**

Trackspace turns a folder of MP3s into an interactive 2D/3D map of your music: genre,
timbre, mood, rhythm, key and tempo decide where each track lands. Explore clusters,
search by sound, find similar tracks and move files between folders. Everything runs
locally.

![Trackspace — Camelot wheel lens, tracks coloured by key](screenshots/hero.png)

## Quick start

**Prerequisites:** Python 3.10+, Node 20+, Chromaprint (`fpcalc`) and FFmpeg (`ffmpeg`/`ffprobe`, for lossless→MP3 upload transcoding and non-MP3 decoding):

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

Open <http://127.0.0.1:5111> (the writable **admin** port, bound to loopback). The same
process also serves the shared **user** port on <http://127.0.0.1:5112> (`--user-port`,
`--host`) for sharing — point a tunnel at that port. There, anonymous visitors can
browse public libraries; users can register/log in, upload their own music library
(folder tree, resumable chunks — lossless files are transcoded to 320 kbps CBR MP3),
and toggle their library between public and private (default public). Admin-only
mutations remain blocked on the user port. User libraries live under
`users/<username>/library/` (gitignored; override with `TRACKSPACE_USERS_DIR`,
quota via `TRACKSPACE_USER_QUOTA_GB`, default 200). On the shared user port, **+** in
the Folders sidebar opens the browser upload for your active library (logged-in owners
only); the admin port keeps **+** for adding a folder path to the legacy admin library
(it appears in the outer library rail as admin's library alongside user libraries),
with roots persisted in `data/roots.json`.
Analysis runs in the background and the map fills in as embeddings arrive.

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

**Sharing:** point a Cloudflare Tunnel at the user port (`5112`), never
the writable admin port (`5111`); see [`cloudflare.md`](cloudflare.md) for the
workflow, keeping the tunnel URL stable, and the security checks.

## What you can do

- **Explore musical maps** — switch lenses with `E`: Genre (default), Timbre, Rhythm,
  Mood, Character, Harmony, Key, Tagging and Tempo; toggle 3-D with `3`.
- **Compare grooves** — [Rhythm](musical-lenses.md#rhythm-and-resolved-tempo) combines
  beat similarity with a model trained on your library. Tempo uses a shared BPM
  estimate for spiral position and colour. Hover the BPM chip to see its source.
- **Explore compatible keys** — Harmony blends sound and key proximity. Key
  gives fixed key positions. Select a track to compare the file tags with audio
  analysis. An optional [local key model](musical-lenses.md#resolving-key-and-comparing-estimates)
  can fill gaps using cached MERT embeddings. The [catalogue and multi-excerpt
  tools](musical-lenses.md#catalogue-and-multi-excerpt-comparison) compare key and
  BPM estimates in the inspector. Only the explicit catalogue fetch uses the network.
- **Organise without leaving the map** — drag a selection onto a folder to move its
  files, and sort unsorted folders with the folder head.
- **Search by sound or text** — one box for title/artist/folder and descriptions like
  "warm dub techno".
- **Find similar & describe** — nearest / anti-tracks and phrase descriptions for a
  track or selection, with your own custom phrases alongside the built-in bank and
  library labels.
- **Sort an unsorted folder** — train the folder head on your own folder structure,
  then review and apply an undoable move plan (or imprint an external folder).
- **Listen while you browse** — hover preview (drop/break/intro sections) and a
  selection playlist.
- Press `F1` for the full shortcut overlay.

![Tempo spiral lens](screenshots/tempo-spiral.png)

## Check a folder for duplicate recordings

Install FFmpeg alongside Chromaprint, then run this offline scan from the project root.

```bash
.venv/bin/python -m backend.find_duplicates "/path/to/music"
```

Each output line is a JSON pair of paths to review. The scan reads MP3, WAV, FLAC,
M4A and OGG files recursively and recomputes full fingerprints each run. It never
changes files or library caches. Errors go to stderr and give a nonzero exit status.

The scan tolerates small encoding differences. It compares raw Chromaprint frames,
then checks aligned mono waveforms in two-second windows. It skips short (under
30 seconds) and low-variation audio and rejects duration differences over 250 ms.
It can miss duplicates with padding or edits. Very similar masters can still match,
so listen before removing anything.

## How it works

```
scan → fingerprint → features, rhythm, structure
     → MAEST (genre) · AllMusicCaps (sound + text) · MERT (timbre, mood, …)
     → weighted vectors → t-SNE map + Leiden clusters
```

Analysis only reads your audio. Files are written only when you apply moves. Caches
live in `data/` (override with `TRACKSPACE_DATA_DIR`); embeddings and queries never
leave your machine.

**Flags:** `--trust-remote-code` enables MERT's pinned modeling code (required for the
Timbre, Rhythm, Mood, Harmony and Tagging lenses); `--allow-download` lets it fetch
uncached MERT weights; `--no-mert` disables MERT; `--no-genre-full` disables the
genre-full blocks (the legacy Combined map becomes the default); `--no-maest` /
`--no-clap` skip eager model loads; `-p/--port` and `--host` set the bind address.
Run `python -m backend.app --help` for everything.

## Docs

- `AGENTS.md` — contributor entry point and core invariants.
- `architecture.md` — structure, frontend MVC, backend packages, HTTP API.
- `ui_conventions.md` — interaction rules: canvas, selection, folders, hotkeys.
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
