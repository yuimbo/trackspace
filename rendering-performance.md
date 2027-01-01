# Hover rendering performance

Moving the pointer between tracks used to rebuild the whole map. The largest
improvement came from retaining the projected scatter across hover updates.
Camera movement still requires a full projection. The second pass targeted
that work and the audio stalls that coincided with zooming.

## Hardware test with the local library

Chrome for Testing reported ANGLE Metal on Apple M4 Max. The map used a
3456 × 1930 backing surface at 2× scale. The Genre view contained 7,155
tracks, increasing to 15,544 with external roots enabled. An isolated
profile loaded the local Vite app and live Flask audio endpoints.

With the tooltip visible, drive Ctrl-wheel events (delta Y ±3) each animation
frame between 1× and 1.57× zoom. For cycling, move to another track every
20 frames. For orbit, advance yaw by 0.012 per frame. Discard 10 warmup
frames per case and sample the next 110. Draw times measure synchronous
CanvasView work including submission. Frame intervals measure browser
animation callbacks. Neither measures GPU completion or display presentation.

| Tracks | 3-D scenario | Draw median / p95 ms | Frame p95 ms | Intervals >16.9 ms |
| ---: | --- | ---: | ---: | ---: |
| 7,155 | Earlier zoom, silent | 5.1 / 5.7 | 14.6 | 0 |
| 7,155 | Earlier zoom, native preview starting | 5.2 / 11.6 | 76.4 | 43 |
| 7,155 | Zoom with preview | 2.8 / 3.6 | 14.6 | 0 |
| 7,155 | Zoom and change previews | 2.8 / 3.8 | 14.6 | 0 |
| 7,155 | Orbit with preview | 3.3 / 3.6 | 14.6 | 0 |
| 15,544 | Zoom with preview | 5.9 / 6.6 | 14.3 | 0 |
| 15,544 | Zoom and change previews | 5.9 / 7.0 | 14.4 | 0 |
| 15,544 | Orbit with preview | 6.0 / 7.0 | 14.4 | 0 |

The earlier rows used the retained hover renderer before the camera and
audio changes. Native playback settled after several seconds. Track changes
on a separate audio element reproduced stalls even without app callbacks.
Disabling fog or point blits did not eliminate them. Tooltip updates took
about 0.1 ms. The precise browser-internal cause remains unverified.

Full draws now reuse dense projection slots and motion vectors, compute
motion during projection and defer grid construction until a pick needs it.
Hover playback decodes short windows in a worker and schedules transferred
PCM through Web Audio. Chrome output was muted. Playback clocks advanced
and 1,121 of 1,195 PCM packets contained nonzero samples. Audible quality
was not evaluated. Before the playback changes below, enabling preview took 225 ms including audio
initialization, outside the table. After five seconds idle, the first PCM
arrived 118 ms after hover including dwell, before scheduling latency.
Native fallback can still encounter the original stalls.

## Playback switching and bulk selections

The next pass ran on the same Metal renderer, surface and local library.
Device setup now starts while the app loads folders and library data, even
with the hover toggle off. The toggle handler took 0.2 ms in the final run.
This moves synchronous browser work into loading. It does not remove its
CPU cost or measure time to audible sound. Selection and playlist starts
now share the hover decoder, with the same native fallback.

During continuous 3-D zoom, replace the selection with one track or click a
different playlist row every 20 frames. Then expand the 20-track selection
to the whole library, keep zooming, and clear it. Each row samples 110
intervals after 10 warmups. The rapid runs changed tracks six times each.
These are scripted model changes and DOM events, with Chrome output muted.

| 7,155 tracks | Earlier max ms | Updated max ms | Earlier >16.9 ms | Updated >16.9 ms |
| --- | ---: | ---: | ---: | ---: |
| Switch selection | 382.0 | 14.7 | 3 | 0 |
| Switch playlist | 76.6 | 14.8 | 19 | 0 |
| Select all | 132.0 | 34.8 | 62 | 1 |
| Clear all | 83.5 | 14.7 | 27 | 0 |

The updated rapid run followed slower switches, so the first selection
was already warm. In a separate phase switching every 60 frames, the
first selection still reached 48.6 ms. Across the final run, 27 metadata
replies and 2,089 non-silent PCM packets arrived for 28 open requests.
Fast switches can supersede an in-flight load before playback begins.

The old list mounted 120 more rows each frame until all 7,155 existed.
The new list mounted 35 in this viewport. It keeps the entire playback
order, computes distances once per sort, and restores active and hover
styles as rows enter the window. Folder counts share a selection summary.
Cluster counts use numeric IDs until constructing the UI keys.

With external roots included, adding to 3,500 selected tracks to reach
15,544 took 23.4 ms synchronously and the longest interval was 62.5 ms.
Clearing peaked at 34.6 ms. Continuous zoom with all 15,544 selected
had a 14.7 ms p95 interval and no intervals above 16.9 ms in 110 samples.
Draw p95 was 10.5 ms, including 5.3 ms p95 in the crisp selected-dot pass.
These figures describe animation callbacks during short local runs.
They cannot establish performance at 120 Hz or audio continuity.

## Earlier synthetic benchmark

Run `npm run dev` in `frontend/`, then open `/hover-bench.html` in a visible
tab. The page uses synthetic data and needs no backend. It exercises the real
CanvasView, tooltip and WebGL shaders. It sets the hover target directly and
draws once per animation frame. Keep the tab foregrounded until results appear.

The sample below used headless Chromium on macOS, a 1200 × 740 CSS pixel map,
14,000 tracks in 140 folders and a roughly 60 Hz frame clock. Software WebGL
was enabled. Each row covers 100 frames after ten warmups. The baseline uses
the renderer from `10c1a32`. The current page also forces full redraws as a
control so the two paths can be compared on the same machine.

| View and work | Draw median / p95 (ms) | Frame interval median / p95 (ms) | Intervals over 25 ms |
| --- | ---: | ---: | ---: |
| 2D original hover | 14.6 / 16.2 | 16.7 / 16.7 | 1/100 |
| 2D updated hover | 0.5 / 0.6 | 16.7 / 16.8 | 0/100 |
| 2D updated shared wide bloom | 0.3 / 0.4 | 16.7 / 16.8 | 0/100 |
| 2D updated full redraw | 12.2 / 20.4 | 16.7 / 16.8 | 3/100 |
| 3D original hover | 25.2 / 69.4 | 33.3 / 83.2 | 88/100 |
| 3D updated hover | 0.4 / 0.5 | 16.7 / 16.7 | 0/100 |
| 3D updated shared wide bloom | 0.3 / 0.7 | 16.7 / 16.8 | 0/100 |
| 3D updated full redraw | 22.4 / 25.0 | 33.3 / 33.4 | 73/100 |

Draw time includes JS, tooltip work, command submission and any synchronous
waits inside the call. GPU completion can happen later. Frame intervals come
from consecutive animation callbacks. The 25 ms threshold flags long gaps at
60 Hz. It is not a hardware dropped-frame counter. These are individual runs,
so small differences and tail values can vary. The wide case measures movement
within an already drawn library-wide bloom. The normal case crosses folders.
Neither measures the first index build, real pointer events, audio startup,
network requests, sidebar DOM updates or the user's hardware GPU.

## What changed

- Picking already used a 3 × 3 grid neighbourhood. The subsequent full redraw
  projected every track, rebuilt the grid, updated motion data, repacked GPU
  buffers and composited the map again. Even with drawing stubbed, the original
  hover loop took about 8.5 ms median in a separate Vitest CPU check.
- A transparent retained canvas holds the scatter, lens guide, selection,
  fog and scope glass. The top canvas owns hover dots, rings and controls.
  This costs one extra RGBA surface, about 3.4 MiB at the test size and DPR 1
  or 13.5 MiB at DPR 2, before compositor overhead. Full requests take priority
  over queued hover requests. Resize, changing track lists or selection, and
  unsettled motion prevent reuse. The Canvas2D fallback draws the full scene.
- The active bloom variable has one index. Exact classes use path sets.
  Tempo and key ranges test one representative per distinct value using the
  model's match rules. A projection lookup resolves only matching dots,
  including faded background dots. Unchanged blooms can keep their GPU data.
  Range changes, a new track list or replacement assignment maps invalidate
  dependent results. Highly distinct tempos can still approach a linear scan.
- Both WebGL layers use four vertices with 11 floats each and a reusable
  six-index quad. Dynamic uploads drop from 312 to 176 bytes per point
  (44% less). For 14,000 points that saves about 1.82 MiB per full upload.
  The static index buffer costs 24 bytes per allocated quad. A trial using
  instanced quads regressed sharply on the headless renderer, so it was removed.
- Preview callbacks can refresh the card without upgrading a pending hover to
  a full draw. Docked cards skip synchronous size reads. Playlist highlights
  intersect the smaller set of rows or matches. Structure responses only
  refresh cards for the corresponding track.

## Server-side hot paths

The request path behind the canvas was trimmed alongside the renderer: idle
workers pre-check the queue with a read before opening SQLite's write transaction
(and use a 5 s fallback sleep; enqueues wake them immediately), projection fits
and Nyström placement run on the shared thread pool instead of the Flask request
thread, a 3-D request holds one lazily acquired projection slot across its 2-D
reference + 3-D fit, and route fan-outs reuse the signature-keyed track-info
snapshot instead of re-walking the library.
