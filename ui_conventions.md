# Trackspace — UI conventions

Frontend interaction rules and invariants: the canvas, selection, folder tree,
commands, and hotkeys. System shape lives in `architecture.md`; the audio/ML
pipeline in `audio_pipeline.md`.

---

## Canvas viewport

The canvas works in a **normalised world space (0 – 1 × 0 – 1)**.
All lens coordinates live in this space; `w2s` / `s2w` convert between world and screen pixels.

**Aspect is isotropic.** `w2s` / `s2w` use one scale for both axes: at zoom 1 the
unit world square maps to a centred square of side `min(w, h) − 2·PAD` (same
pixels-per-world on x and y); extra width or height is margin, never stretch. A
wide viewport therefore widens the visible context (and the 3-D horizontal field
of view) instead of distorting the scatter, scopes, or perspective. Fit view uses
`viewportAspect()` so wide bounds can use the wider inset while keeping that
uniform scale, and `minZoom` is a fixed constant independent of aspect.

The viewport state (`vp.ox`, `vp.oy`, `vp.zoom`) lives on the model so it can be persisted,
but viewport pan/zoom **does not emit `"change"`** — it just calls `canvas.scheduleDraw()`
directly to avoid triggering sidebar re-renders on every scroll tick. Wheel zoom anchors
on the hovered dot when the pointer is over a track, else on the pointer position.

### Position animations (`animPositions`)

`CanvasView.animPositions` is a single overlay that *all* position animations write
(lens transitions, incremental layout updates, scope re-layouts). Because they share one
map, they must also share **one** `requestAnimationFrame` handle so that starting a new
animation cancels the previous one — otherwise two loops interleave and the dots flicker.
`EmbeddingCoordinator` owns that frame and the overlay. New position animations must be
routed through the coordinator, not start their own rAF loop.

### Scatter points

The scatter is one WebGL point pass (`lib/point-layer.ts`): every point is an individual
anti-aliased screen-space disc (`POINT_RADIUS` = 4 px, perspective-scaled in 3-D),
alpha-composited over a transparent canvas. No field target and no thresholding, so each
track keeps its own crisp silhouette and colour; overlapping dots do not merge into one blob.

`CanvasView` builds one `PointSpec` per visible track from the same screen positions the
scatter would have drawn, then blits the layer's canvas under the overlays. When the layer is
unsupported (no WebGL2 or shader link failure) the scatter falls back to the plain 2-D
`_dot` loop. Point alpha fades search misses, ghosts and fog without changing the disc size.
External-root tracks are marked `PointSpec.external` and painted opaquely over one another into
an isolated WebGL layer, which is composited **behind** the library points at
`model.externalOpacity` (default 0.3, tunable in **View options → Rendering**). In 3-D the
external and library points share the front-depth pre-pass, so depth ordering stays real; at
ambiguous depth the external layer composites first and library points keep precedence over
it. A grey point — a track the head cannot place, or an unanalysed one — is marked
`PointSpec.under`: it draws beneath the coloured points, so a grey dot never covers an
informative hue.

Full projections reuse dense track slots and update pooled motion vectors inline.
The first pick after projection builds the hit grid on demand.

**Motion blur** (`lib/screen-motion.ts`) is an always-on analytic shutter: each full draw diffs
every visible track's projected centre and radius against its previous projection, scales the
step to a fixed exposure (`MOTION_EXPOSURE_MS` = 12 ms, sweep capped at `MOTION_MAX_PX` = 128
px), and passes `PointSpec.motion = [dx, dy, dr]`. The vertex shader widens the quad to cover
the current and trailing discs; the fragment shader computes the exact fraction of the shutter
interval the swept disc covers each pixel, so a fast sweep fades naturally and costs no tap
loop. History resets on an idle frame gap (> 100 ms), a canvas resize, or
`prefers-reduced-motion`. Any moving frame arms a 60 ms trailing settle redraw (pushed forward
by each active frame and cancelled by a crisp one), so the last blurred frame cannot remain
when panning stops or mouseup races a pending rAF. **View options → Rendering** tunes exposure
(`0` = off), the trail cap, the 3-D perspective/shading sliders and external-track opacity live
and persists them in the model; `?motionExposure=` / `?motionMax=` / `?persp=` still override
the session. Fitted viewport tweens, position lerps and 3-D orbit motion keep their history so
the shutter follows the move.

**The scatter persists between hover frames.** With WebGL2, a transparent Canvas2D
layer between the glow and `#viewport` retains the map, fog, glass and selected dots.
Selection is excluded from the GPU point pass. The ordinary disc stays in the map
when hovered, with a larger crisp dot or selection ring painted on the interaction
canvas. Both GPU layers share the indexed quad layout in `lib/webgl-layer.ts`.
Run `npm run dev` in `frontend/` and open `/hover-bench.html` in a visible tab to
compare full and hover frame pacing on 14,000 synthetic tracks. See
[rendering-performance.md](rendering-performance.md) for measurements and limits.

Hit testing stays CPU-side on `CanvasView.positions`; a click between the discs
falls back to `nearestInBlob`, which takes the nearest member of the cursor's 3×3 screen-grid
neighbourhood (only when it holds at least two points, so a far lone dot is never grabbed).

### 3-D view

`model.view3d {on, yaw, pitch}` is a client-side view option, persisted in localStorage.
Two gates read it: `model.is3d` (the *mode*: production **3-D** on a projection lens, or
the eval gallery's selected artifact being 3-D — query string, interactions, scope
rules) and `model.shows3d` (the *rendering*: `is3d`'s gate that stays true while the
collapse tween runs). Toggle: the `3D` tab beside the lens tabs, or the **3** key
(`EmbeddingCoordinator.setView3D` in production, which refetches with `dims=3` — a true
3-D t-SNE, cached separately from the 2-D layout; `EvaluationCoordinator.toggleDims` in
the eval gallery, which switches the current group to its precomputed 3-D sibling).

- **Camera.** `lib/camera3d.ts` rotates the unit cube about its centre and applies a slight
  perspective (`model.view3d.persp`, default 0.6 = the ceiling, `0` = orthographic; persisted
  and tunable live in **View options → Rendering**; `?persp=` overrides it for one session).
  The rotated x/y go through the same isotropic `w2s`, so pan/zoom are unchanged and the
  perspective stays undistorted at any viewport aspect (wider screens show more horizontally,
  they do not stretch x against y); `depth` (0.05–1, 1 = nearest) and the perspective `scale`
  (point radius) are the only new values. Every world→screen consumer of track positions goes
  through `CanvasView._trackScreen`.
- **Transition.** `model.view3dBlend` (0 = head-on orthographic, 1 = full 3-D, not persisted)
  scales yaw, pitch, perspective and the depth shading; `EmbeddingCoordinator._tweenBlend`
  animates it on its own rAF handle (it moves a camera parameter, not a dot, so it may run
  alongside a position lerp). A toggle is one gesture: the blend tween and the dot lerp start
  together (`TOGGLE_MS`) once the new layout is applied, so a slow 3-D fit delays the whole
  motion rather than splitting it. Like a lens switch, a hovered or focused selected track
  in view keeps its on-screen position across the toggle (the viewport pan tweens on the
  shared position frame). The map draws no grid, units, or bounding frame.
- **Gauge.** A 3-D layout is fitted so its head-on orientation matches the same lens's
  2-D layout (`lens_gauge.gauge_layout_3d`; z sign anchored per stable gauge family).
  The served frame is then normalised per axis, so x, y and z each fill `[0, 1]`: the
  2-D x/y overlay is approximate, not exact, and the map fills the unit volume. The 2-D
  layouts are already aligned across lenses, so 2-D↔3-D and 3-D lens switches keep a
  consistent orientation.
- **Controls.** Alt+drag or middle-drag orbits; with the cursor near a point, Alt+drag pivots
  around that nearest point instead of the cube centre — except on a scope member dot, where
  the pivot is the scope centre itself. Pivoting compensates `vp.zoom` for the pivot's
  changing perspective scale and pins its screen position, so the scope keeps the same
  on-screen size and place while the camera orbits around it. Alt+Shift+drag and trackpad scroll pan;
  wheel zooms, and Ctrl/Cmd+scroll zooms too. In 2-D, Alt/middle-drag still pan. Orbit persists
  on mouse-up, not per move.
- **Depth-aware points.** `PointLayer.render(points, true, shade)` MAX-blends each pixel's
  nearest solid disc depth, then fades points behind that front surface within a thin slab, so
  depth layers stay separate. Far points are also darkened (`depthShade`). Hit testing picks the
  front-most candidate within the hit radius. Real size: a point's radius is
  `POINT_RADIUS · scale` and the crisp hover/selected disc scales the same way, so nearer dots
  draw larger in proportion to their distance. The depth/pre-pass runs only when the context can
  render a half-float target; otherwise points still draw, with depth occlusion off.
- **Distance fog + depth of field.** The far cap of the cloud is a sphere's opposite pole, not
  what the orbit view is looking at, so it fades into the background and stops taking hits:
  `fogAmount(depth, bias)` (`canvas-view.ts`) ramps 0 → 1 between `FOG_START` and `FOG_END`
  (normalised depth 0.5 → 0.3, 1 = nearest) and the point alpha drops by up to `FOG_FADE`. At
  `FOG_BACKGROUND` and beyond a dot is *background*: its points go to a separate pass that is
  blitted **blurred** (`_blitFog`, `ctx.filter` — the canvas-filter blur used by the scope glass)
  under the sharp points before it, and it is never hovered, clicked or lassoed. A panned view
  (`_panBias`) recedes the window by up to `FOG_PAN_BIAS`, so the horizon it panned to stays
  legible. Scope members are exempt — an opened lens never fogs — a selection takes only
  `SELECTION_FOG_SCALE` of the fog (so the active yellow stays crisp, hittable and unblurred),
  and the search-field glow fades with its dot.
- **Cel sun shading.** The point shader reads each disc fragment as a matte sphere cap (normal
  inferred from the fragment's offset from the dot centre, in the camera's +y-up frame) and
  cel-shades it with one orthogonal sun: a single hard terminator, everything on the sun side at
  full brightness, only the crescent facing away dropped to a flat shadow tone. During a motion
  sweep the normal follows the closest point of the trail so the shading stays attached to the
  dot; at blend 0 the light term is exactly 1, so 2-D colours are unchanged. Sun
  azimuth/elevation, terminator position (`shadowEdge`) and shadow darkness (`shadowTone`) are
  uniforms fed from `model.shading`; the shipped values are `DEFAULT_SHADING` in
  `lib/point-layer.ts` (sun 120°, elevation 60°, shadow edge 0.60, tone 0.60). The shader
  multiplies the lit/shadow mix by `u_shadowGain` (`shadingBrightnessGain`), which integrates
  the visible disc and normalises its average brightness to the unlit 2-D dot (≈1.22 at the
  shipped defaults, exactly 1 when the shadow tone is 1). **View options → Rendering** exposes
  all four live and persists them (sanitised by `sanitizeShadingTune`).
- **Glow.** In both views the transparent WebGL glow canvas sits behind the scatter.
  Each halo is compact (`HOVER_GLOW_R`) and covers the background (fogged) group too,
  faded in step with each dot's fog. Every selected crisp dot carries a slight SDF halo in
  the selection colour (`SELECTION_GLOW_R` / `SELECTION_GLOW_ALPHA`) so the selection set stays
  legible as a group; the focused selected track (`CanvasView.focusedPath`) is excluded from
  that uniform pass and instead gets a much stronger halo (`FOCUSED_GLOW_*`) in its own track
  colour, a slightly larger dot and a persistent accent ring (`FOCUSED_RING_GAP`). Whichever track
  is currently audible (`previewTrackPath` / `previewPlaying`) carries a pulsing halo at its own
  position and in its own colour — including a transient hover preview that moves with the
  cursor — pulsing at the track's BPM (driven by the live audio clock via
  `CanvasView.previewClock`, kept animating by a glow-only canvas frame). The previewed track
  (`previewTrackPath`) also draws with the selected dot look even when it is not in the
  selection: the larger `DOT_R_SEL` radius, lifted selection fill and the selection iso-outline
  stroke around it (the scatter layer is rebuilt when the previewed path changes).
  The same pulse reacts to the realtime playing audio: `PreviewStream` splits off a silent analysis branch
  (source → 60 Hz high-pass → analyser → zero-gain sink) before the preview volume gain, so
  sub-bass rumble is filtered from detection without colouring playback; the analyser uses a
  wide −80..0 dB window and is unsmoothed at 1024 points (~21 ms). The native `<audio>`
  fallback gets the same analysis branch via a persistent `MediaElementAudioSourceNode`
  (element volume stays authoritative; a failed tap degrades to zero flux). `lib/bass-flux.ts` reads the 60–180 Hz
  intensity and temporally high-passes it (fast EMA minus slow EMA), normalizing the
  positive onset by its rolling 4 s p80 so that p80 maps to amplitude 1. It emits a
  smoothed 0..1 onset level (`AudioPreviewContext.bassFlux`, wired to
  `CanvasView.previewFlux`) and the actual normalized onset value (`bassImpulse` /
  `previewImpulse`), all fading in over 0.3 s after playback starts, resumes or
  seeks so the silence-to-audio cut never pulses. `u_bassFlux` drives the halo's
  radius/alpha as a quick attack/decay envelope; the continuous impulse value is
  sampled into `GlowLayer`'s bounded ring history every 16 ms (peak-held, cleared on
  track switch/stop) and uploaded as `u_impulses[24]` of `(progress, strength)`. The
  fragment shader draws one expanding wavefront per recorded sample — sharp leading
  edge, short inward tail, fading with progress, completing in 1.15/4 s — so rings
  are emergent from the actual heard onset history, not generated from a clock.
  BPM-less audible tracks get the pulse with rate 0 (no beat accent, flux/rings still
  react); reduced motion uses the stronger static halo only with no flux reactivity.
  A glowing **non-selected** dot grows by `GLOW_DOT_GROW`
  **screen** px (halo and dot stay one unit at any perspective scale) and rings itself in its own
  colour mixed 50 % toward black (`_glowRingColor`). Selection keeps `DOT_R_SEL`, but its fill is
  the track's own colour lifted slightly in OKLCH lightness (`SELECTION_FILL_LIFT` /
  `liftOklchLightness`) rather than a solid selection fill. The selection colour trace is one
  iso-outline around the union of all selected dots (1 px, 80 % opacity; `SELECTION_RING_WIDTH` /
  `SELECTION_OUTLINE_ALPHA`, expanded silhouette behind the fills) so overlapping selections never
  draw internal strokes; each adds a separate
  outer target-glow ring (`HOVER_SELECTED_RING_GAP`)
  when hovered (canvas dot, playlist row, search hit or Properties row) so the hover stays legible
  without mixing the two looks.
- **Scopes are spheres** (`Scope.shape === "sphere"`, centre `cx,cy,cz`, radius `r`), the one
  shape whose members do not change under orbit; membership is tested in cube coordinates
  (`scopeContains(..., wz)`) and the outline is a projected circle. X+scroll opens one at the
  cursor (centre = nearest dot within 20 px, else the cube-centre plane); X+drag originates at
  the nearest dot (same snap) with the drag distance as radius. Toggling 2-D ↔ 3-D with a
  scope open converts it (circle/box ↔ sphere) and re-lays it out.
  - **Contents are the flat 2-D scope view**, never a nested 3-D map: the scope lens is always
    fetched with `dims=2` (shared cache with 2-D), and the members are drawn *billboarded* —
    a flat disc facing the camera at the sphere's projected centre, not rotating with the orbit.
    The layout fills that disc (FG-squircle, see below); on screen the members are then pulled
    `SCOPE_SAFE_ZONE_PX` (10 px) toward the centre, so they stop just short of the rim.
  - **Solid sphere.** Anything that is not a member and projects inside the circle is pushed
    radially OUT of it, into a thin band hugging the rim, and ghosted by how much of the disc
    covered it (`wormhole()` in `canvas-view.ts`: `WORMHOLE_BAND`, `GHOST_FADE`); nothing foreign
    ever sits inside the outline, whatever the orbit. A ghost sinks to the lowest depth so it cannot
    occlude the contents, is neither hoverable nor selectable, and its search-field glow follows
    it out.
  - **Frames.** A scope member's position carries its own frame (`MapPos.billboard`: the sphere
    centre it is laid out around), and a move between two frames (scope open/close/lens switch,
    2-D↔3-D conversion) is stored as `{…, from, mix}` and blended in *view* space by
    `CanvasView._viewFrame` — never lerped in world coordinates, which would glide toward an
    unrelated cube point before snapping.
  - **Frosted glass.** The scope disc is a pane of glass over the rest of the map: it blurs and
    tints the outer blobs (`_drawGlass`: clip + `ctx.filter` blur self-copy +
    background tint). The scope's members render sharp on top. Blur radius is `?glass=<css px>`
    (default 7, `0` = tint only); without `ctx.filter` support (Safari) the tint alone is used,
    stronger. During an active X+scroll resize (`model.scopeResizing`) the self-blur is skipped and
    the flat tint is used, so the gesture stays responsive; the full blur returns when it settles.
    Two faint curvature cues sit on the pane so it reads as a sphere rather than a flat
    lasso: a specular glint toward the cel sun (`sunDirection`, so it follows the shading sliders)
    and a sky-over-ground gradient standing in for an environment reflection.
  - **Frame batching.** The canvas snapshots width/height, camera sin/cos, the projected sphere circle
    and billboard anchor frames once per draw; per-track projection reuses them instead of
    recomputing DOM sizes and trig for every point. `scopeContains` and `wormhole` test squared
    distance first, so the common outside path skips a square root.
- **Weight sliders** work live in 3-D: the landmark Jacobian is dimension-agnostic and the
  frontend approximates z like x/y; a Jacobian fetched for the other dimensionality is never
  applied (`_jacobianKey` carries `dims`).

Gallery mode (`?layout_eval=1`) blocks every write client-side and never persists
view settings; see layout-evaluation.md. Hover-to-play works unchanged in it.

---

## Selection model

`model.selected` is a `Set<string>` (track paths, not objects).
Always use `model.trackByPath(path)` to resolve paths back to track objects.
The path is `folder/filename.mp3` relative to `MUSIC_ROOT`; an empty-string folder
means the track sits directly at the root.

On the canvas a **plain drag always box-selects**, from empty background or from
directly on (or snapped to) a dot; a plain click on an unselected dot selects just
that dot, while a plain click on a dot already in the selection keeps the whole
selection and only focuses that track in the inspector. Modified drags keep their
meanings (Shift lasso, Ctrl/Cmd box-intersect, Alt pan/orbit); **Mod+drag** on a dot
starts the folder-drop drag: releasing over a folder row moves the selected files there
(disabled on the read-only user port).
`CanvasInteractionController` treats a pending dot press as a click until
the pointer moves past `DRAG_THRESH`, then becomes a box selection (plain drag) or a
lasso (Shift+drag) from any start point. → *Hotkey system* (`MOUSE_HINTS`).

One selected track is **focused** — the one the inspector shows, the map rings/glows more
strongly, and the selection preview auditions. It is the explicitly chosen track (playlist row
click/playback, or a plain click on a selected dot) while that track stays selected; otherwise
batch selection previews the track nearest the mean of the selected tracks’ normalized
similarity vectors (`POST /api/tracks/centroid`), and the selection playlist is ordered by
distance from that same centroid. This uses the library’s clustering weights
across views. Missing vectors are skipped. If none are available or the request fails,
preview and playlist fall back to map centrality. The controller mirrors this path to
`CanvasView.focusedPath` for the visual treatment.

---

## Adding new interaction surfaces

1. Add a callback slot to the relevant View (`onFoo: ((…) => void) | null = null`).
2. Implement it in `Controller._wireViewCallbacks`.
3. If it changes model state structurally → call `m.emit("change")`.
4. For hover, bloom or preview-only changes use `canvas.scheduleHoverDraw()`.
   Category highlights can use `scheduleGlowDraw()`. Use `scheduleDraw()` for any
   change to positions, visibility, selection, camera, colours or search. A full
   draw takes priority when requests share a frame.

---

## Folder tree (HTMX + Flask)

- HTML must keep CSS class names expected by `trackspace.css` and by `FolderTreeCoordinator` delegation
  (`.folder-row`, `.folder-label`, `.folder-children`, `data-folder-toggle`, etc.).
- Query params: `active` and `active_folders` = current `model.folder` (see `FolderTreeCoordinator.refresh()`);
  `pending_rename` = optional relative path for auto-opening rename after create.
- Within each parent, subfolders sort by descending selected-track count, including
  descendants. Ties keep the server order, which returns when selection clears.
  The New folder control stays first.
- Roots are grouped by role: My library first, then a muted **External** section
  (`.folder-section-label`, `.folder-row-external`). Root rows carry `data-root-id`,
  `data-root-role` and `data-root-abs`.
- **Rows carry no inline action icons.** Hovering a row opens a single action popout
  (`#folder-actions`, `.folder-actions`) to its right; `FolderTreeCoordinator` builds the
  buttons from the row's data attributes and hides the popout on leave, scroll, or resize.
  Cluster rows use the same toolbar (`#cluster-actions`) with the shared canvas actions
  (**F** Select tracks, **S** Isolate, **H** Fit view, **Alt+S** Exclude).
  Each button shows a glyph, a label, and — where the action has a global hotkey — a `<kbd>`
  badge (`focus-folder` **F**, `isolate-selection` **S**, `fit-view` **H**,
  `exclude-selection` **Alt+S**, reveal **O**). The buttons dispatch through `runCanvasAction` (the same
  `Controller._runCanvasAction` the hotkeys call), `FolderTreeCoordinator.revealInFinder`,
  `POST /api/roots/role`, `POST /api/roots/remove` (after a `confirm`), `POST /api/folders/create`,
  or the head panel's imprint prefill via `onImprintRoot`.
- **One leading marker per row.** Expandable rows show only a large coloured chevron in
  the folder/cluster's own colour; leaf rows show a matching dot in the same slot (no
  separate swatch), with tighter root padding and depth indentation (`10px` per level).
  The active folder label highlight follows the selection and clears when the selection
  empties. With a folder row hovered, **ArrowUp**/**ArrowDown** move a cursor across the
  visible rows from the pointer's row (hover target + focus, without selecting), **Space**
  or **Enter** selects the focused row, and **ArrowRight**/**ArrowLeft** open/close the
  current row. On the read-only user
  port (`model.readOnly`) only the canvas/view actions remain in the popout:
  reveal, rename, New subfolder, root role/remove, imprint/project-here, the
  inline `+ New folder` rows, double-click rename, and root-row drags are all
  hidden or disabled. Upload stays the only write surface there.
- **The Folders header** is `#folder-head`: the `<h2>` and a compact **+** button
  (`#btn-add-root`, top-right of the same row). On the admin port it adds a legacy root
  (*+ Root*); on the shared user port it opens the upload chooser panel for the active
  library when that library is manageable and is hidden otherwise. The legacy root-add modal and
  Finder-drop root import never open on the shared port. There is no drop-hint text.
- Root rows: *role* flips My library ↔ External via `POST /api/roots/role`; *remove* drops the
  root via `POST /api/roots/remove` — files stay on disk and cached analysis is kept, so
  re-adding restores it. **Right-clicking any folder row reuses the same row action popout**
  (there is no separate context menu); folders inside an External root additionally carry
  *Project folder structure onto here*, which prefills the projection target with that folder's
  absolute path (the root's `data-root-abs` plus the row's relative path) through the
  controller's `onImprintRoot` dep, which opens the head modal. Folder labels are keyboard
  focusable (`role="button"`, `aria-haspopup="menu"`): Enter/Space activates, while
  **Shift+F10** or the **ContextMenu** key opens the same row action menu (`role="menu"`)
  and focuses its first enabled item. ArrowUp/ArrowDown move between enabled items
  (wrapping), Home/End jump to the ends, and **Esc** or **Tab** closes the menu and returns
  focus to the folder label; menu buttons carry a `:focus-visible` ring. Alt-click toggles
  the folder exclusion on/off. Dragging a root row out of the sidebar shows the **drop zone**
  (below) and removes the root after a `confirm`.
- **Adding a root is always an explicit role choice.** *+ Root* opens the modal (path from the
  clipboard); a **Finder drop** on the sidebar opens the same modal with the dropped path
  prefilled rather than silently adding a library root — a dropped folder may be a download the
  user wants **External**. The modal's *External (not My library)* checkbox sets the `role` sent
  to `POST /api/roots/add`. A drop with no absolute path shows the warning **anchored at the drop
  point** (`toast(…, { x, y })`), not in the global stack; an internal root-row drag that is
  released in place is a no-op and never reaches the drop handler.
- **Drop zone to remove a root.** While a root row is dragged, `#root-drop-zone` (`.root-drop-zone`,
  at the left edge of `#main`, just right of the sidebar) appears with a red gradient outline and a
  trashcan glyph; dropping the row there (or anywhere outside the sidebar) removes the root after a
  `confirm`.
- **Selected-tracks overlay** (`#selected-folders-overlay`) floats right-anchored
  beside the inspector inside `#selection-dock` (a 240 px stacked column: selected
  tracks, then playlist). It breaks the
  current selection down by folder /
  BPM / key / cluster, with a **Descriptions** tab that lazily `POST`s the selected
  paths to `/api/tracks/describe` and lists the top AllMusicCaps phrases for the selection's
  unit-mean centroid. Clicking a description row runs the phrase as a semantic search
  (`onSearchTerm` → `SearchView.setQuery`); the section shows "Asking AllMusicCaps…", the
  described/total track count, or an inline error.
- **Selection playlist** (`#selection-playlist`, `PlaylistCoordinator`) stacks below
  that overlay in the same right dock. It lists the individual selected tracks in
  order of distance from the same deep-embedding selection centroid
  (`POST /api/tracks/centroid`), nearest first. Tracks without vectors sort last by
  artist/title; before the order resolves or if the request fails it falls back to
  the projected map centroid. Playback shares the preview transport.
  Above 80 tracks, the list mounts a window of fixed-height rows with overscan
  and spacers. The playback order still includes every track. Keep the 34 px
  pitch in `PlaylistCoordinator` in sync with the row height and 1 px CSS gap.
  Each row's swatch (and hover outline) uses the active colour mode, and the row list
  mirrors the map's hover highlight: hovering a dot, a playlist/search/Properties row,
  or a category target glows the matching rows too. Category/bloom matches get a weak
  highlight; the specifically hovered track gets the full-opacity highlight and is
  scrolled into view if the playlist is scrolled past it. Hovering a row glows its dot in the
  map and shows the same simple hover preview over that dot. Playlist row
  hover auditions the track
  through the hover preview; if full playlist playback is active on a different track it
  is temporarily suspended while the hover lasts and resumes when the hover leaves (the
  active track itself is never double-played). Clicking an auditioned row
  promotes playback without restarting it. The card's seekbar updates in place as preview metadata/structure land,
  so the card itself does not rebuild/flicker. Clicking the header play button starts from the first track (or pauses/resumes
  the active one); clicking a row starts that track and makes it the inspector's
  primary track (`onPrimaryTrack`), and `ended` advances to the next row (also making
  it primary) until the list finishes or the active track leaves the selection.
- **External visibility is a view-modifier chip**, not a graph control; the
  chip contract is in `design-patterns.md` → *Active view modifiers* and the
  visibility/refit behaviour under *Hotkey system* below.

---

## Folder colours (family tints)

`dirColor` (`lib/colors.ts`) paints a folder as a tint of an ancestor's hue — its
*anchor* — mirrored server-side by `backend/services/dir_colors.py` for the Jinja
folder-tree swatches.

- Palette coordinates live in **OKLCH** (constant perceptual lightness/chroma per tier,
  emitted as sRGB hex), so folder, cluster, tempo and key colours read with consistent
  brightness and hue spacing. The default anchor is structural: a root and its top-level
  folders keep the path-hash OKLCH hue (one vivid colour per playlist), and a deeper
  folder inherits its top-level ancestor's hue. OKLCH lightness/chroma deviate by a
  per-path hash and the deviation halves per nesting level below the anchor
  (`0.5^(below-1)`), so a subtree reads as one colour family that tightens as it
  deepens. A small always-on sibling hue wiggle (`FOLDER_SIBLING_DH`, ±6° at depth 1)
  joins that decay so same-depth siblings separate in hue, while the hue-contrast
  multiplier adds extra within-family hue spread on top. The anchor's own hue stays
  fixed, preserving the family base colour.
- `backend/services/folder_anchors.py` overrides the anchor per folder with a semantic
  one: a folder is a *variation* of its parent when the two subtree centroids are at
  least `VARIATION_MIN_COSINE` similar in the map's weighted space, and a variation
  inherits its parent's anchor. So `GENRES/<genre>/<subgenre>` reads as one family
  while uncorrelated folders each start their own hue. Folders too thin to measure fall
  back to the root role (external roots are never variations).
- The server embeds the anchors in the folder-tree partial (`#dir-anchors`);
  `FolderTreeCoordinator` reads them into `setDirAnchors`, which the canvas, tooltips
  and rule chips share. With no anchors the structural rule applies, so the golden
  vectors still hold.
- The anchor build runs on a background thread: the partial only reads the cache, so
  the library load never waits on a full-library gather (the first read returns the
  structural fallback). The tree is refetched when the scan finishes and when a run
  drains, so the semantic colours appear once the embeddings exist.
- The build streams its phases as `colors_progress` events (`scanning files` →
  `gathering vectors` → `weighting vectors`), shown as a *Folder colours* row in the
  analysis panel and a hoverable status-bar readout, so a long walk is not silent.
- The two implementations must agree byte-for-byte; both suites assert the shared golden
  vectors in `frontend/src/lib/dir-color-vectors.json`.

---

## Right panel (inspector)

The right column is the **Inspector**, not a tabbed status panel. It is collapsed
(`#right-panel.hidden`) while the selection is empty and only appears once at least
one track is selected. Both side panels are fixed overlays above the canvas (stopping
above the 28 px status bar, which therefore spans the full horizontal screen): the
left sidebar is a 240 px overlay (`--sidebar-width`) and the inspector uses
`--inspector-width`. Opening/closing the inspector never changes the canvas size or
relayouts the map; the root-drop zone starts at the sidebar's right edge, the
right-anchored selection dock shifts left to stay visible beside the inspector,
view-modifier chips sit at the top-left of the canvas, and the canvas re-measures
its top-tabber reserve when the inspector toggles:

- **Primary selected track** (`#inspector-section`, driven by `InspectorView`) is
  shown whenever any track is selected. There is no separate multi-selection list in
  the inspector — the selected-tracks panel / playlist own selection management.
  `Controller._syncInspectorSelection` tracks `_primaryPath`: it is forced by a
  playlist row click/playback or a canvas click within the current selection (or
  preserved while still selected) and otherwise falls back to the most central
  selected track (`_resolveSelectionPreview`), recomputed when the selection set changes,
  and mirrored to `CanvasView.focusedPath`. The inspector `×` deselects the primary
  track only, handing the inspector to the next selected track (or collapsing the
  right panel when the selection empties). The rich content is **flattened** (no tabs/folds):
  header with title/artist, folder + cluster tags and canonical Key/BPM chips
  (competing estimates in a hover tip; hovering glows the matching tracks and
  clicking selects and fits them) and close; a transport seekbar (play/pause
  + progress/time); a full-width **Describe** strip of clickable AllMusicCaps phrases
  (with a *click a phrase to search* hint); then the full-width **Coordinates** grid
  (audio-feature bars and semantic axes together); then a full-width **Similar tracks**
  group holding the quiet segmented
  `Nearest | Farthest` ranking control and a virtualized, scroll-paged ranked result
  list (no separate list heading or similarity score; each scroll near the end
  fetches the next 20-row page from `GET /api/tracks/similar?offset=…`). Each
  result row also carries folder/cluster chips in the same style as the inspector
  header; they hover-glow and, on click, select and fit every visible track in that
  result's folder or cluster. The distance filter is not in the card: it lives on
  **A + scroll** (map-native widget and the proximity view-modifier chip). A
  full-width **Steer** block closes
  the panel. When the library finishes loading (not in read-only eval mode) the app
  fires a non-blocking `GET /api/tracks/similar/warm` so the server's whole-library
  similarity matrix is built before the first selection; opening the inspector never
  pays that gather. Steer shows track-specific suggestion chips (the opposite pole of the
  track's strongest calibrated axes, one per category), a free-text direction input
  (placeholder *more guitary*), a `Strength` 0–1 slider (default 0.5) and ranked
  steered results; suggestions load on selection, and typing/strength changes never
  rebuild the card until a steer is submitted. Selecting another track starts a fresh
  inspection; clearing or multi-selecting hides the section.
- **Status** is no longer a right-panel section. A tiny **Status** button in the
  status bar (`#analysis-toggle`, outside the inspector) opens the floating
  `#analysis-popout` above the status bar; its close button or **Esc** closes it
  (consuming the Esc before it reaches the selection). The popout opens with a
  unified **Progress** section (`#progress-overview` — upload, library scan,
  analysis queue, layout, folder colours rendered by `StatusView` from `Model`),
  then the upload controls, coverage bars, **Analyse selected**, per-stage
  retrigger, broken files, and the Folder head tooling directly (no
  Advanced-analysis fold). The status bar itself shows only the base track count;
  every active row and its details live in the Status popout. All existing analysis
  ids stay the same so `AnalysisCoordinator` / `HeadCoordinator` are unaffected.
- The right panel holds only the selection-driven inspector; there is no tag/batch
  editor or tab strip. View options live in the status-bar View popout
  (`#view-options-popout`).
- **Search is not here.** It is a row in the corner active filters list, with its
  results underneath (see *Search prompt and map highlight*), and commits to an
  **active view modifier** chip.
- **View options are not here either.** Lens and colour live in the persistent top
  tabbers (a click or **E** / **C**); hover preview lives in the status bar (see
  *Hover preview and tooltip*); and the contextual display toggles live in the
  status-bar **View** popout (`#view-options-popout`). There is no View tab. The
  button appears whenever at least one of its `.view-option` rows is relevant;
  tuning controls (source weights, genre weights, **All influences**,
  layout mode + dimensions, perplexity slider (default 75), openTSNE iteration
  budget, and **Projection tuning** — every processing recipe knob) sit inside its
  **Advanced** fold.

## Head modal

`HeadCoordinator.openModal` opens `#head-modal` — the **Sort a folder** dialog for
**projecting the folder head onto a folder of unsorted tracks**. It is reached from the
Analysis panel's **Folder head → Sort folder…** button, or from the shared folder-row
action menu — right-click any folder row, or focus its label and press Shift+F10 /
ContextMenu (`FolderTreeCoordinator._bindFolderContextMenu` routes every row's click to
`_showFolderActions`; folders inside an External root get *Project folder structure onto
here*). Training and the archive tools live in the **Analysis panel's Folder head
section** (see below), not in this dialog, so the modal stays focused on the fan-out.
The main actions are *Analyze* (`.btn-primary`) → *Review plan* → *Apply moves*
(`.btn-danger`, confirms, disabled until analysis). Opening focuses the *Project onto*
path input; `Modal` traps Tab inside the `aria-modal` dialog and restores focus to the
opener (button or folder label) on close via Esc, `×`, or backdrop click.

- **Project folder structure onto here** fills `#head-imprint-path` with the folder's absolute
  path and shows it in `#head-modal-target`, then opens the modal.
- **Project onto** takes an absolute path (prefilled from the right-clicked external folder),
  calls `POST /api/supervised/imprint/analyze`, then polls
  `GET /api/supervised/imprint/status` until `pending == 0` before *Review plan* and
  *Apply moves* run the ordinary `POST /api/supervised/fanout`. The fan-out is always
  `recursive`, so nested files under the target are gathered and lifted. The ephemeral root is
  dropped via `POST /api/supervised/imprint/finish` after the moves land. *Apply moves*
  is the only step that touches disk and always confirms first. The plan note reports how
  many tracks matched, how many went `Generic/`, and how many were left `unmatched` (too
  far from every learned folder to be placed). The *Sort unmatched into Generic/&lt;genre&gt;/&lt;style&gt;*
  checkbox (default on) sends `generic`, filing unmatched tracks under their top Discogs
  label. The **Match floor** slider (0–50th pct, default synced to the installed head's
  `match_percentile`) sends `match_percentile` with the fan-out request; releasing it
  re-runs the dry-run plan once the imprint target is analysed, previewing the resulting
  matched/unmatched counts.
- **Undo moves** reverses the last applied fan-out batch through
  `POST /api/supervised/fanout/undo`; it is enabled only while a batch is available
  (`GET` on the same path) and disabled again after a successful undo.
- **Discard** appears only when `GET /api/supervised/imprint/temp_roots` reports an
  imprint a closed browser left behind; it drops those roots via
  `POST /api/supervised/imprint/discard` without touching the files.
- Esc, the `×`, or a click on the backdrop closes the modal without reaching the global Esc
  handler.

---

## Command pattern (optimistic UI + undo)

`frontend/src/command.ts` implements a command pattern for state-mutating operations.

**Flow:**  `execute()` applies to model synchronously (optimistic) → UI re-renders →
`commit()` fires the API call in the background → on failure, `undo()` auto-reverts.

**Interface:**
- `execute(m)` / `undo(m)` — sync model mutations (inverse of each other).
- `commit()` — async API call; throws on failure to trigger auto-rollback.
- `undoCommit()` — optional reverse API call fired when the user hits Ctrl+Z.
- `effect` — declares which post-apply side-effects to run (`"change"` or `"change+htmx"`).

**CommandManager** lives on the Controller. The `afterEffect` callback (set up in the
constructor) maps effects to event emission, HTMX refresh, and `saveLS()`. Undo stack is
linear, capped at 50 entries. Undo is blocked while a `commit()` is in flight.

**Concrete commands:** `RenameFolderCommand`, `MoveTracksCommand`.

**Adding a new command:**
1. Implement the `Command` interface in `command.ts`.
2. Pick the right `effect` (`"change"` for most, `"change+htmx"` if folder tree must refresh).
3. In the controller, replace direct `postJSON` + model mutation with `this.cmdMgr.run(new YourCommand(...), m)`.
4. Ctrl+Z undo works automatically via the stack.

---

## Hotkey system

`frontend/src/hotkeys.ts` owns all keyboard shortcut definitions and dispatch.

- **`HOTKEY_MAP`** — single array of `{ action, key, code?, mod?, shift?, alt?, gesture?, label, title, description, dispatch? }`.
  Each entry defines a named action (e.g. `"undo"`, `"fit-view"`) with its key binding. `title` is the
  short overlay heading; `description` is one plain sentence and **never mentions another key or modifier**
  (a vitest guards this) — a variant that behaves differently is its own entry (`Shift+X` is
  `scope-lens-prev`, `M`+scroll is `preview-volume`), and `gesture` marks a pointer gesture performed
  while the key is held. Entries with `dispatch: false` are still declared here for the F1 overlay and for
  UI badges, but their keydown/keyup is owned elsewhere: the canvas gesture keys
  **X**/**M**/**D**/**Shift** by `CanvasInteractionController`, and **F1** by the shortcuts overlay in `main.ts`.
- **`MOUSE_HINTS`** — pointer-only hints shown in the F1 overlay but not dispatched. Each has a stable `id`
  (referenced by the F1 zone table), a `title`, and `chords` (`{ mods, key?, gesture? }`) so the
  modifier is data, not prose.
- **`SHORTCUT_ZONES`** — the F1 overlay's layout: one zone per main-screen affordance, each carrying
  `anchors` (CSS selectors + attachment points, tried in order) and groups of actions and mouse-hint ids.
  `shortcutCoverageProblems()` asserts every binding and hint appears in exactly one zone (covered by
  vitest), so a new shortcut can't silently vanish from the F1 overlay.
- **`HotkeyManager`** — listens to `keydown`, matches against `HOTKEY_MAP`, and fires
  registered handlers for the matching action. The controller calls `hk.on("action", fn)`.
- **`renderShortcutOverlay(container)` / `layoutShortcutOverlay(container)`** — populate and position
  the F1 overlay. The overlay is a non-modal, pointer-transparent HUD: each zone is a compact floating
  card glued near the real UI affordance it describes (folders beside the sidebar, lens/colour below the
  canvas tabbers, filters by the active-filter chips, statusbar hints above the statusbar, canvas
  gestures around the viewport edges). Every chord renders as icon caps —
  modifiers (⌘/Ctrl, ⌥/Alt, ⇧) in fixed slots, the key, and a dashed gesture cap (`drag`, `scroll`, …).
  **Sibling** entries (same key or gesture, different modifiers) listed next to each other in a group
  form one `.shortcut-cluster` with a left rule and aligned cap slots, so the modifier — not text —
  distinguishes them. Multi-key actions (`/` and ⌘F) show both chords in one row; each row carries its
  description as a hover title. `layoutShortcutOverlay` runs on open and resize. Rendered once at startup
  in `main.ts`.
- **`hotkeyLabel` / `hotkeyBinding` / `hotkeyCode` / `hotkeyKey`** — lookups every render site uses
  (folder-row popout, view-modifier chips, tooltip seekbar) and the gesture handlers use to match their
  physical key, so no key or label is hard-coded outside this module.
- **`applyHotkeyLabels()`** — fills static markup from the table: `[data-hotkey-action]` gets the action's
  label as its text, `[data-hotkey-title]` gets the description as its `title`, and `data-hotkey-template`
  substitutes `{key}` into a prose `title`. Called once at startup in `main.ts`.

Canvas visibility filtering is described to users as **isolate** (only the bloom class, hovered
element, or selection remains; action `"isolate-selection"`, **s**), **add to solo** (add the target
to the current solo filter; action `"add-to-solo"`, **Shift+s**) and **exclude** (remove from view,
often repeated; action `"exclude-selection"`, **Alt+s**).
Implementation still uses `hiddenPaths` and `hiddenFolderPrefixes` on the model.

**S** first solos the **hovered dot's bloom class** (`Model.bloomPaths`) — for folder colour that is the
whole subtree under the bloom's ancestor, i.e. the left-browser folder-click behaviour; for every other
variable it is the range-aware bloom class. With no dot hovered it acts on the *hovered navigation
element* — a folder row, a cluster row, or a card chip (key/BPM); the selection is only the fallback
when nothing is hovered. The live hovered canvas dot always outranks a lingering off-canvas hover
target. The navigation element is one `HoverTarget` descriptor resolved by
`CanvasInteractionController.effectiveHoverTarget()` (live hovered dot first, else the hovered
off-canvas target); `Model.trackMatchesHoverTarget` is the only place a target is interpreted. See
`design-patterns.md` → *Navigation targets* before adding another element of this kind.

**Cycle preview section** (action `"cycle-preview-section"`, **W**; backward with
**Shift+W**, action `"cycle-preview-section-prev"`) advances the hover preview through
the sections the auditioned track has (drop → break → intro) and re-seeks the audio; the active
marker is highlighted and labelled in the tooltip's seekbar (`model.previewSection`).

**Selection bloom cursor** (action `"cycle-selection-bloom"`, **D**; backward with **Shift+D**) is a
second marker drawn around the **top colour tabber**, separate from the active-mode highlight. It picks
the variable used for the **selection bloom**: hovering a bare dot glows every track that falls in the hovered
track's bloom on the cursor variable (`Model.trackBloomsWith`). So the map can be
coloured by one variable and bloom by another.

**The cursor ring borrows the hovered class's colour** (`trackColor(hovered, selectionBloom)`), so it reads as
that class; with nothing hovered it is the warm default. **The hover card** shows the hovered track's class in
**all** colour modes at once (folder, cluster, tempo, key), each at its own bloom range, so a widened range's
meaning (`+2 parent directories`, `±15% BPM`, `±3 steps`) is visible there alongside its value. The
categories are laid out in two plain grid columns: tempo/key in the narrow left column, folder/cluster
in the wider right column (the inspector header reuses the same grid); the compact card is 294 px wide. **D** is owned by
`CanvasInteractionController` (`dispatch: false`): a bare tap moves the cursor, but
**D + scroll** sets the bloom **range** and shows a cursor-adjacent panel (`CanvasView.showBloomHud`),
mirroring **M**. Clicking a colour tab sets both the colour mode and the cursor, so the mouse can pick the bloom
variable too. The cursor and range persist in `localStorage`.

**The range is the bloom's tolerance, and it means something different per variable** (`lib/bloom.ts`, one
module so the matcher and the HUD cannot disagree): folder and predicted folder climb *N parent directories*
(a wider range includes sibling subtrees under a shared ancestor), tempo allows *± N % BPM*, key allows *± N Camelot
steps*; cluster steps through the available **clustering levels** — the bloom matches at a resolution some levels
finer or coarser than the active cluster colouring granularity (`model.clusterBloomOffset`, clamped to the
coarsest/finest ends). **Each variable keeps its own range** (`model.bloomRanges`,
keyed by `BloomRangeKey`; folder and predicted folder share one slot, since they are the same directory climb), so
widening the tempo bloom does not also widen the folder bloom. The scroll is **additive**, not the volume's
multiplicative taper, because range 0 (exact class) is a real state a scroll must be able to leave. The HUD names the
meaning (`+2 parent directories`, `±16% BPM`, `exact key`, `1 level finer (3)`) instead of a bare percentage; for
cluster the meter marks the bloom level's position across the coarse→fine list (no slider when there is only one
level). Switching away from cluster colouring or the cluster bloom cursor resets the cluster bloom offset to the
active granularity.

**Colour mode** (action `"toggle-clusters"`, **C**; backward with **Shift+C**) cycles `model.colorMode` through
folder → predicted folder → cluster → tempo → key. The active mode is always visible in the **top colour tabber** (below the lens
tabber) and can also be clicked there; there is no separate select. Selecting cluster while none are
available is refused with a warn toast. Moving the cluster **granularity** slider (resolution) applies
live, as the handle moves, and switches to cluster colour, so the re-partition it triggers is visible rather than
hidden behind another mode. The tempo and key modes reuse the polar geometry of their lenses
(`bpmSpiralPolar` / `camelotPolar`) — angle → hue, radius → brightness — so tracks close on that map read as
close in colour. Each of those two modes shows its own status-bar colour legend (key
palette or tempo-octave guide). See `design-patterns.md` → *Persistent canvas tabbers*.

**Predicted folder** colours each track by the folder head's nearest learned folder (`dirColor` of the predicted
virtual path), not the track's own folder, so the map shows where the head *thinks* a track belongs. It is fetched
lazily on first selection from `GET /api/supervised/predictions` (`model.folderPredictions` +
`model.folderPredictionMatches`) and invalidated when the head changes (a drained supervise job or an import).
A track the head has **no prediction for** is **grey** (`CONFIDENT_MISS_COLOR`), so the map never hides a track
the head places — a prediction equal to the track's current folder still takes that folder's colour. The
**Confident only** checkbox (`#head-confident-fold`) is a **view option** in the top-right options
panel, shown only while the *Predicted folder* tab is active. Checked (`model.headColorConfident`, the
default) is the same rule the fan-out uses: a projection too weak to clear its class's match floor is also
grey. Unchecked is *All nearest*: every track with a projected folder takes its nearest folder's colour.

**Reveal in Finder** (action `"reveal-in-finder"`, **O**) opens the folder of the hovered
element (or the focused selection's track) in the OS file manager; the same
`FolderTreeCoordinator.revealInFinder` serves the folder-row action menu and skips the
read-only user port.

**Show external tracks** (action `"toggle-external"`, **V**) toggles `model.showExternal`; the
permanent **Showing External / Hiding External** chip mirrors it and is the click target. Hiding externals
is a visibility filter, so the chip is never dismissed and carries no ×. While hidden, the External section
is dimmed (`#folder-tree.externals-off`) and the row action popout greys out *Project folder structure onto
here*, offering *Show external tracks* at the top instead. External dots draw at half alpha
(`CanvasView._pointSpec`); positions ride along with every projection request
(`EmbeddingCoordinator._projectionQueryString` sends `include_external=1` whenever
`model.externalRootIds` is non-empty). Showing externals **always refits** the map with them
included (`fit_scope=all`); hiding returns to the library-only fit — the controller watches
`showExternal` changes and calls `refreshProjection()`. There is no refit toggle or **R**
hotkey. A chart fetched before the tree revealed the roots is healed once in the background by
`FolderTreeCoordinator._healExternalPositions`; `_syncExternalRoots` reads roles from the
swapped tree, so a role change only needs a tree `refresh()`.

**Predicting folders** walks the library server-side, so while
`model.folderPredictionsLoading` is set the status bar shows *Predicting folders…* — otherwise selecting the
*Predicted folder* colour mode looks like nothing happened until the map recolours.

**Inspector** is driven by the current selection rather than a pin gesture: select a
track to inspect it, deselect or multi-select to clear it. See *Selected-track
inspector* below.

**Adding a new hotkey:**
1. Add an entry to `HOTKEY_MAP` in `hotkeys.ts` with its key, display `label`, and `description`.
2. Register a handler in `Controller._bindKeyboard` via `hk.on("your-action", () => { ... })`; a gesture
   key instead matches in `CanvasInteractionController` using `hotkeyCode` / `hotkeyKey`.
3. The F1 overlay and every `<kbd>` badge update automatically; static markup opts in with
   `data-hotkey-action` / `data-hotkey-title`.

---

## Lenses and scopes

The UI half of the embedding-space view; the pipeline it drives is in `audio_pipeline.md`.

### Lenses

- Harmony favours compatible keys within the learned sound map. Camelot fixes
  the key positions. Key colour, wheel geometry, bloom, filtering and navigation
  use the file tag, then the optional library model, then the DSP estimate.
  The inspector identifies the source and shows differing audio estimates.
  Tempo geometry, colour and navigation use `resolved_bpm` with legacy fallback.
  The BPM chip shows its source on hover. A file tag can settle half/double
  disputes. Rhythm uses L21 and an optional library-trained groove vector.

- `model.lensId` selects the lens. The built-ins (`BUILTIN_LENSES` in `lib/lenses.ts`,
  in **E**-cycle order) are `combined`, `maest`, `supervised`, `timbre`, `rhythm`,
  `mood`, `mood_axes`, `harmony`, `camelot`, `tagging`, `tempo`; the genre lens
  `genre_full` replaces `combined` when enabled (`availableLenses`; `maest` and
  `supervised` are dropped from the cycle via `GENRE_HIDDEN_IDS`), and legacy ids resolve
  through `legacyToGenreLensId` (`clap` → `timbre`, removed `tags` → `genre_full`).
  `mood_axes` is a deterministic lens whose positions come from `/api/lenses/mood`
  (`positionsUrl`), with the selected `x`/`y` contrasts in the query; the View options
  panel exposes the pair as selects and clicking an on-canvas pole label opens a list
  picker for that axis. Hover over a pole label never snaps to a dot beneath it.
- Hotkey **E** cycles the available lenses forward; **Shift+E** cycles backward. The
  **top lens tabber** always shows them with the active lens highlighted, so the
  change is legible without a separate selector and a tab can be clicked directly.
- A projection lens requests a source subset (`sources=`) from the backend; the
  combined lens projects every frozen source and exists only as the `--no-genre-full`
  fallback. The source set is part of `layout_revision`, so each lens caches its own
  coordinates.
- The **Genre** lens (`genre_full`) is the **default map lens**: it replaces the
  Combined map, and the single-source MAEST / Folder-head probes are hidden from the
  cycle when it is enabled (`maest`/`supervised` return only in the Combined
  fallback). The rest of the cycle — Timbre, Rhythm, Mood, Mood axes, Harmony,
  Tagging, Camelot, Tempo — remains. It is a **canonical recipe**, not a
  source/weight selection: the backend fixes its source blocks, weights (8 tunable
  keys) and 50/0 multilevel t-SNE budget (the gallery 500/250 is an explicit
  override), so the query sends `recipe=genre_full` instead of `sources=`/`w=`. A
  server started with `--no-genre-full` disables its layer-7/MERT analysis blocks and
  the frontend falls back to the Combined map; MERT is additionally gated by
  `--no-mert`. Switching to it is a **view only** — it changes the projection, never
  the cluster assignments; re-clustering to the genre space is a separate, explicit
  action (the Clusters tab's rebuild, `POST /api/clusters/rebuild` with
  `recipe=genre_full`). The Genre map's tunable weights preview live in the **View
  options** panel (draft through the in-memory Jacobian; **Apply** re-clusters + exact
  refit; **Reset** restores the exact applied baseline; a server-off source's slider is
  disabled). See `research.md` → *Genre lens & Genre-full rebuild*.
- Layouts are **pre-warmed in the background**: after the cluster pass drains the
  durable queue runs one low-priority `layout` job per built-in projection lens, and
  whenever a full projection response is served it also enqueues every other built-in
  lens for the same view options (dimensionality, fit scope, external flag, iteration
  budget) — so the current view warms the other views ahead of time instead of leaving
  them cold on first switch (measured; see `audio_pipeline.md` → *Projection methods*).
  A **user request preempts the prefetch** (`services/projection_priority.py`), so a
  switch never queues behind several prefetched fits. The status bar shows it as
  **Preparing views**; a lens whose revision is unchanged is a no-op.
- While a lens is loading, a **throbber pill** names the **target** lens and an elapsed
  readout (`Loading Timbre · laying out · 12s`) — the map keeps showing the previous
  lens until the new layout lands, so the spinner is what makes the wait legible. It is
  drawn **stacked below** the analysis pipeline pill rather than replacing it, so track
  analysis progress can never hide a lens switch. A `layout_progress` phase carries its
  request's query, so an older overlapping request's phase is ignored. The background
  `layout` prefetch is **not** shown on the canvas (only in the status bar), so
  background work never looks like the shown view is computing.
- The deterministic lenses compute their base positions client-side from cached audio
  features. To keep same-key / same-BPM tracks from stacking, they fetch the Harmony
  (Camelot) or Rhythm (tempo) map layout once per track set and build two orthogonal
  embedding axes per class: the contrastive lateral axis toward neighbouring class
  sets and its orthogonal subjective axis. Both are rank-normalised across the class
  with the same empirical mid-rank helper as Mood axes spread, filling the local cell
  in 2D rather than a thin tendril. The lateral rank fills the Voronoi half-gap
  (up to 50 % toward each neighbour marker); the orthogonal rank spans ±`0.05` /
  `0.04` map-space radial variation, every class at full range. Classes missing
  map positions fall back to a deterministic per-class orbit over the same local
  axes and neighbour steps. They draw their
  guide under the dots: the Camelot rings + key labels, or the tempo spiral.
- Canvas positions come from the selected lens; tracks without embedding data are
  **hidden**.
- Mode transitions animate: positions lerp over ~340 ms via `canvas.animPositions`.
  During animation, tracks have interpolated positions; after animation completes,
  `animPositions` is cleared and the canvas falls through to embedding positions.
  If a hovered track (or else a focused selected track) is in view when the lens
  switches, the viewport pan is tweened on the same frame so that track keeps its
  on-screen position in the new lens; without one (or when the new lens cannot place
  it) the camera stays still.
- On startup the controller requests the map layout (`EmbeddingCoordinator.ensureAndProject()`),
  which may trigger embedding generation. If required models are still loading in the
  background, the frontend polls every 3 s until ready.
- During generation the controller opens an `EventSource` on `/api/embeddings/stream`.
  As embeddings complete, PCA is re-fetched at intervals (roughly every 10 % of the
  batch) so dots appear progressively on canvas rather than all at once.
  Incremental PCA intentionally skips `context_tags` / `context_folders`
  (semantic weighting) to avoid contending with the generation thread for
  the AllMusicCaps model; the final TSNE/UMAP projection after generation applies
  full weighting.
- Switching projection method or source checkboxes re-fetches positions from the
  backend and animates the transition.
- **Source weights drag.** Dragging a *Source weights* slider applies a first-order
  approximation of the layout from the server's cached Jacobian
  (`EmbeddingCoordinator.applyApproximateWeights`) so the map responds without a
  refit; the full re-cluster + re-layout runs only on **Apply**. The Jacobian is
  fetched once per weight vector (cached by the query string) and only after the base
  layout has landed (`_applyWeights` awaits `refreshProjection` first), so its S+1
  fits never contend with the base pass; a missing Jacobian falls back to the full
  recompute. The base layout streams its phase as `layout_progress`, rendered by the
  canvas pill and status bar (`model.layoutProgress`).
- **Viewport moves tween.** Fitting to a result set (`fitViewToPaths`) and the
  folder/cluster fit animate `m.vp` through
  `EmbeddingCoordinator.tweenViewport`, which reuses the shared animation frame, so
  the camera glides and the user can see *where* the view went. The same shared frame
  drives the lens-switch focus pan (see *Lenses*) so the camera and dots move in step.
  A single-track (or
  degenerate) result set **pans only** at the current zoom — it has no extent to fit,
  so homing one hit centres it instead of jumping to the ~16× a 0.05-wide window
  would give.
- **The hover preview follows the hovered dot.** Its anchor is the hovered track's
  *current* screen position each frame, so a tweened move carries the card with it
  rather than leaving it at a stale screen position.

### Scopes

A scope is a circle or box on the canvas whose tracks are re-laid-out by another lens,
so a cluster can be read in a different space without leaving the map.

- Hold **X** and drag to draw a **box** from the press point; **X + Shift + drag** draws a
  **lasso**, selects the enclosed tracks, and promotes that selection into a scope fitted to
  their bounds (box in 2-D, sphere in 3-D). Selection/lasso scopes carry an explicit
  `Scope.members` set, so only the selected/lassoed tracks enter the scope even when
  unselected tracks sit inside the fitted bounding region. **X + scroll** opens a
  **circle** scope at the cursor or scales the open one uniformly (it starts small in *screen*
  space and grows outwards, so it reads the same at any zoom; growth is exponential in the
  wheel delta so a trackpad's burst of events accumulates). A **box** scope draws small
  edge and corner drag handles on its outline; dragging one resizes that axis independently
  while keeping the opposite edge anchored (the same preview/debounced-refine flow as
  X+scroll). The scope starts on the last-used
  scope lens immediately. A bare **X** tap with **selected tracks and no open scope** turns
  the selection into a scope fitted to their outer bounds — a box in 2-D, a sphere in 3-D
  (smallest extent clamped to `SCOPE_SELECTION_MIN`, with a tiny boundary pad). Promoting a
  selection clears it; exiting that scope restores the promoted paths only if no other
  selection was made while the scope was open (a selection-change listener marks the
  pending restore dirty). With a scope
  open, a bare **X** / **Shift+X** tap **near the scope** cycles its lens (forward /
  backward) through `scopeLenses()`; **far outside** it it closes the scope and animates its
  tracks back out, as does **Esc** or a click outside the region. The open scope is a
  `scope` view modifier chip (labelled with its lens), so **Esc** pops it as the newest
  modifier.
- A tab bar of the available lenses is drawn just outside the region; clicking a tab
  switches the scope's lens (morphing between the two layouts) and remembers it as the
  default for the next scope.
- Membership is frozen from the tracks' *outer* positions when the scope opens, so the
  re-layout cannot move a track across the boundary. A track the scope lens cannot place
  but whose outer position is inside the region is **hidden**, so the region only shows the
  re-layout. Membership is a world-space test (`scopeContains`); the canvas draws the
  region's screen image — a circle for a circle, a rectangle for a box (the isotropic
  world→screen transform preserves the region's aspect) — so the outline always encloses
  exactly the scoped tracks and never an out-of-scope one.
- The in-scope positions are the scope lens's layout min-max normalised and mapped into the
  region: a circle and a sphere fill their **disc** (the FG-squircle mapping bends the square
  onto the disc, so the layout reaches the rim on every ray), a box fills its full extent (so a
  wide or tall box is used). A deterministic scope lens is instant, a projection scope lens
  reuses its cached global layout. The tab bar lists all built-in lenses.
- **Semantic scopes refine their own subset.** When the scope lens is a projection
  lens (Timbre, Genre, Rhythm, …), `openScope` / `setScopeLens` / resize POST the
  in-scope paths to `/api/embeddings/projection` and fit a fresh PCA→t-SNE on just
  those tracks instead of slicing the library-wide lens layout. The server isolates
  the fit key from the library fit, the frontend caches by `(lens query, path set)`
  and coalesces identical in-flight requests. Deterministic scope lenses (Camelot,
  Tempo) keep computing their positions locally and instantly. During X+scroll the
  scope outline and a local preview (rescaled positions; newly included tracks
  seeded from their outer positions) follow synchronously every event; when the
  membership changes, one subset fit is debounced (`SCOPE_REFINE_DEBOUNCE_MS = 140`)
  until the gesture settles, while an unchanged membership reuses the cached raw fit
  with no request. `_scopeOuterCache` caches outer positions and membership scans so
  a resize does not re-read every track's position per wheel event. While a semantic
  refinement is loading, the previous embedding stays on screen and fully
  interactive, and `model.scopeRefining` draws a non-blocking “Refining scope…”
  spinning pill attached to the scope outline (opposite the lens tabs, never in
  the bottom-left modifier stack; no centred overlay). `_scopeSeq` cancels stale
  responses and clears the flag. Clicks inside the region still select normally while refining;
  a click outside the region always dismisses the scope, even mid-refinement. The refined 2-D layout is aligned onto the previous positions
  with a rigid Procrustes fit (rotation/reflection + translation, scale ignored,
  shared tracks only), then uniformly rescaled around the scope centre to fit the
  margin-inset region (`lib/procrustes.ts`) — never clamped point-by-point, so no
  positional information is collapsed onto the boundary; 3-D cube previews are
  skipped as correspondences. All scope layouts (deterministic and refined) map
  into the inset region (`SCOPE_VIEW_MARGIN = 10%`), leaving a visual margin inside
  the outline. Newly opened scopes expand their region by `SCOPE_OPEN_SCALE = 1.5`
  (clamped to the existing min/max scope extents).
- While a scope is open, switching the outer lens drops the scope.

### Left sidebar tabs (Folder, Clusters)

The left sidebar (`#sidebar`) owns two mutually exclusive full-height views behind
a sticky tab strip (`#sidebar-tabs`, `LeftPanelBinder`, shared `PanelTabsBinder` with
the right panel):

- **Folder** (`#folder-section`, default) — the folder tree.
- **Clusters** (`#cluster-section`) — microgenre granularity label + slider on one row,
  cluster tree and **Rebuild clusters** (no cluster-count caption line). The tree is cut at the active **Granularity**
  level, and intermediate levels are skipped when every parent's split is too
  lopsided to distinguish meaningful subgroups (less than 10 % of a parent in
  non-dominant children). Concatenated Leiden cuts are not strict subsets, so the
  backend attaches each finer cluster to the coarser cluster it overlaps most
  (`overlap` = shared tracks). Cluster names are deduplicated coarse → fine:
  repeated words inside one name, words inherited from ancestors and words used
  by earlier siblings are stripped, falling back to the raw top style when that
  would otherwise leave an empty name. The API carries per-level assignments so
  hovering any tree node glows and selects its members at that depth; clicking a
  node selects its members at that depth without changing the active granularity. Like
  the folder tree, rows whose clusters contain selected or canvas-hovered tracks
  glow, and selected branches auto-open and close again when deselected. Folder
  and cluster rows both use the shared count pill: the selected count alone
  (emphasis on the number), revealing `/total` on hover; classes with no
  selected tracks show the total alone. Totals count the tracks currently
  visible under the active filters, not the whole library. The selected-tracks
  overlay uses the same row and count component. Cluster colors follow the tree like folder colours: each
  parent's hue band is subdivided among its children, so related clusters share a
  nearby hue region while siblings stay distinct. Subfolders get a matching hue
  deviation inside their anchor family; folder anchor hues keep their original
  full-wheel distribution so unrelated genre folders stay distinct (at `1×` the
  folder palette matches the original exactly). The **View options → Rendering →
  Colours → Spread** slider multiplies this hue contrast (`model.colorContrast`,
  range `0.5×–5×`, default `1.4`, persisted); changing it repaints the map, cluster
  tree and folder swatches live, and **Load defaults** restores it.

The active tab persists as `model.sidebarTab` in `localStorage`; an unknown stored
value falls back to **Folder**. ArrowLeft/Right and Home/End move between tabs, with
roving `tabindex`.

### Search prompt and map highlight

**Search is a non-modal `⌘F` row in the active filters list.** The query input is
the permanent `.vm-search` row at the end of `#view-modifiers` (the corner active
filters stack), and the ranked result list (`#search-panel` + `#search-results`,
`SearchView`) hangs directly underneath the stack — no backdrop, no focus trap, and
the map stays fully interactive while searching. The result list collapses to
nothing when empty. **Esc** inside the box clears the search and releases focus;
**Enter** (or a result click) releases focus back to the map while the search stays
live as a **search view modifier** chip and the results stay visible. Clicking the
map blurs the box without clearing the search; global hotkeys resume once focus
leaves the input (text-entry focus suppresses them).

Search is **hybrid**: local metadata text matching (`lib/track-search.ts`) merged
with server-side AllMusicCaps semantic similarity (`/api/search`; legacy cache key
`clap`). Metadata is already on the
model, so text hits are instant, cover tracks without AllMusicCaps embeddings, and still work
when the semantic request fails (the result list notes that similarity is
unavailable). Matching normalises case, diacritics, ligatures/lookalike characters,
punctuation and separators (`&` reads as `and`, apostrophes vanish), requires every
query token to match somewhere across title / artist / filename / folder,
and ranks whole-word title/artist matches above folder substrings. A hit found by
both sources is deduplicated and keeps the better relevance score.

- All canvas glow — the search-result halos and the hover halo — is one WebGL pass in
  `lib/glow-layer.ts` on a transparent canvas layered **under** the scatter
  (which is transparent, so the page background shows through); explicit stacking is glow z 0, scatter layer z 1, interaction `#viewport` z 2, so the glow always renders behind the dots. Each point
  is an SDF quad, so N glowing points cost one draw call instead of N radial
  gradients or a full-screen blur. Overlaps take the brightest coverage (a `MAX`
  blend, not additive) with a gradual Gaussian falloff, so a dense region reads as
  one soft zone rather than a pile of bright circles.

- `/` or **⌘/Ctrl+F** focuses the search row. The box searches **as you type**
  (debounced ~300 ms; Enter commits at once, an emptied box clears at once). The input
  stays editable during a fetch, and a response superseded by a newer query is dropped.
  While a fetch is in flight the box dims and a **Searching…** row shows above the
  previous results (`SearchView.setBusy`), so a programmatic search has visible
  feedback.
- **The search is an active view modifier.** Once a query is live, `SearchCoordinator`
  pushes/refreshes one `search` chip (label = the query) and `CanvasView.searchActive`
  follows that, not the input's focus. Dismissing the chip (or **Esc**) clears the
  highlights, the fade and the selection.
- **Matched tracks stand out.** `CanvasView.searchResults` (a `Set`, `null` = no
  search) fades every track the query did *not* match to 15 % alpha, so the result
  set reads against the rest of the map. The selected set *is* the result set, so the
  fade follows `replaceSelection` and clears with the query. `CanvasView.searchField`
  carries the same matched paths with their relevance scores and draws a glow halo
  behind each one — anchored to the result dot itself (scope/animation/3-D included)
  in every lens, so the highlight can never drift from the matches.
- **Whole-library search.** Search is never folder-scoped; the backend ranks across
  every track and the result band uses a fixed 80 % similarity cutoff.
- **Clear and select all.** The query box has a clear (×) button, and the results
  bar carries a **Select all** button that selects every currently visible result
  track through `Model.replaceSelection`. Both are local selection/view operations,
  so they stay available in the read-only eval gallery.
- Result rows have a dedicated **source** column (`text`, `similar`, or `both`),
  highlight the matching substrings in the displayed title/artist/field value
  (`findMatchSpans` maps normalised matches back to original spans), and show a
  context line (`folder: …`, `filename: …`) when the match is in a field not already
  on the title/artist lines.
- t-SNE only preserves local neighbourhoods, so the semantic ranking is a retrieval
  order, not a calibrated distance; the map highlight always shows the actual hits.

### View controls (top tabbers + view options + status bar)

Lens and colour live in the persistent top tabbers (a click or **E** / **C**); the
contextual display toggles live in the status-bar **View** popout
(`#view-options-popout` containing `#view-options`): the *Confident only* checkbox (shown only while the *Predicted
folder* mode is active), the **Common source weights** editor (the combined map's
vector, which also drives microgenre clustering; its Jacobian preview still loads
when the fold opens), the **Genre map weights** preview (only while the Genre map is
active; its 8 tunable keys), the read-only **All influences** fold, and the **openTSNE iteration**
control (only for a projection lens; its budget is stored **per dimensionality** —
keyed by `d2`/`d3`, so all 2-D map lenses share the 2-D override, 3-D keeps its
own, and switching resyncs the control). An empty control (the *Default* preset)
sends no override, so the fit runs the production multilevel chain's 50 normal / 0
early final fit with late exaggeration 1.25; the numeric floor is 50 and an
explicit 50 is a legal override, shown as **Custom** because it is an explicit
deviation. The status-bar **View** button opens the panel (and appears whenever at
least one `.view-option` row is relevant). The status bar's **Shortcuts** button opens
and closes the F1 shortcut overlay, matching the **View** and **Status** buttons.

**All influences** is driven by `GET /api/embeddings/projection-settings`, fetched
with the same query as the layout and cached per query. It lists every source the
projection can consume, but omits rows already represented by an editable slider
above (the combined editor's six keys, or the genre recipe's eight); the remainder
shows its effective weight and why it is fixed (`not in lens`, `inactive`,
`fixed by lens`, or `unavailable` from the server capability — never a
vector-count). A collapsible **Processing (effective)** group renders the effective
folder basis, final-fit exaggeration, sample-init hierarchy, final-perplexity rule,
PCA dim and audio-feature blend/mask as readouts from the payload — editable in
**Projection tuning** above, never as fake disabled sliders.
If the fetch fails the panel says so inline instead of leaving an older lens's
settings on screen; in the read-only eval gallery it shows a fixed note and never
calls the endpoint. Hover
preview is a **right-aligned**
status-bar speaker toggle + volume (`#status-preview`). The status bar does **not** repeat the
active lens — the top tabber is that feedback. `OptionsPanelBinder` owns the hover-preview
control and the **Rendering** sliders (motion blur, 3-D perspective/shading, external-track
opacity); the lens `<select>` and colour `<select>` do not exist, because the top
tabbers are their single surface.

### Active view modifiers

The corner chip stack (`#view-modifiers`) shows the **active view modifiers** — search,
proximity, scope, exclusions, feature-axis filters, shown externals. The stack, its coordinator,
permanent chips, Esc-dismissal and clear-callback contract are canonical in
`design-patterns.md` → *Active view modifiers*; each owner pushes/updates its own chip:

- **Search** — `SearchCoordinator` (one chip, refreshed in place per query).
- **Proximity** — `InspectCoordinator`: the distance filter (A+scroll / map widget) pushes a chip whose inline
  slider still works after the card closes, and whose clear reveals every track it hid.
  The map-native A+scroll widget (cursor slider + track-anchored pill) mirrors the same
  filter while it is open and hides when the chip is cleared.
  Its anchor is the current selection: a multi-selection ranks from the selection
  centroid (`GET /api/tracks/similar?paths=…`, switching to `POST /api/tracks/similar`
  with a JSON `paths` list when the encoded GET URL would exceed the safe budget),
  using `mostCentralSelectedTrack` as the chip's reference track/label; a single
  selection, no selection, or a selection past the server's path cap falls back to the
  reference track alone. It is decoupled from which track the inspector shows:
  selecting different/fewer/more tracks re-homes the ranking around the new selection
  query (no refetch when the centroid query is unchanged); closing the inspector or
  emptying the selection keeps the filter anchored to its last query (and a failed
  re-home keeps the previous anchor). Reopening the inspector restores the ranking
  direction onto its mode toggle. Only dismissing the
  chip (or switching libraries) clears the filter and reveals every track. Proximity hides are tracked in
  `proximityHiddenPaths`, **apart** from the explicit `hiddenPaths`, so the two chips
  never mask each other and each is dismissed independently.
- **Scope** — `EmbeddingCoordinator`: an open scope pushes a chip naming its lens;
  closing it (a lens switch, a click away, **X**, or the chip) removes it.
- **Exclusions** — **one combined chip** whose body stacks the individual rules
  (`ViewModifier.entries`) as coloured rule pills behind their action glyphs (◉ solo /
  ⊘ excluded, with the NOT glyph larger and red). **S** is a fresh isolate: soloing
  another folder/cluster replaces the whole exclusion filter (the previous solo chip is
  dropped, never left stale), **Shift+S** adds the target to the current solo filter, and
  **Alt+S** adds an exclusion that combines with the current filter using AND — even when
  the target is already hidden by the solo. Each stacked rule carries its own row ×:
  removing the last solo rule clears the exclusions, removing an added solo rule re-unions
  the rest, and removing an exclusion reveals just that target. Each rule pill names the
  class it filtered with — a
  folder in its colour family, a cluster/key/BPM in its lens colour — and the readout is
  the keep/exclude set size (`Model.hoverTargetRule` / `bloomRule` / `selectionRule`);
  a long path or a multi-folder selection (capped at two names, `+N more`) lives in the
  chip's hover title. When no exclusions remain (the chip's clear or **Esc**) the
  chip is dropped. It deliberately does **not** count the distance filter's hides.
- **Filters** — one chip per active filter group. A permanent
  **+** button at the end of the stack opens a popup filter list showing every
  supported type (Tempo, Key, Energy, Dance) with its icon and hint; choosing one
  seeds that type's default through `Model.setFilterRange` (an axis already
  filtered keeps its edited range). The list supports arrow/Home/End navigation,
  closes on Esc/selection/outside pointerdown, and returns focus to the + button.
  The chip control and readout follow the type in `lib/filter-axes.ts`:
  scaled axes (Tempo, Energy, Dance) use a compact dual-thumb range slider with an
  **effective-value** readout above each handle (BPM for Tempo, 0.00–1.00 for
  Energy/Dance, never the raw percentile); dragging the filled middle band
  translates the whole range without changing its width. **Key** is circular — a
  12-tick circle-of-fifths ring with an arc and two draggable/keyboard-adjustable
  handles, where lo > hi wraps through 0 (C at top, clockwise in fifths), with its
  key-range readout above the ring, and dragging the selected arc rotates both
  handles while preserving the arc width. **Mode is folded into the Key widget**:
  two Major/Minor toggle pills sit beside the ring (both pressed = any mode;
  with both active, pressing one isolates it; with only one active, pressing
  either toggle enables both again). The Key chip stays visible
  while either its key arc or its mode restriction is active; all-keys plus both
  modes is the null/lingering state. One Key chip is pushed for the combined
  filter, with `filterRanges.key` and `filterRanges.mode` persisted separately in
  the model. The ring selects **tonic** positions in fifths (C at top); relative
  major/minor are distinct tonics three fifths apart (C major at C, A minor at A),
  not collapsed into one spoke — the Mode toggles choose the quality. Every type
  has a matching glyph in `lib/chip.ts` (key signature, metronome, lightning,
  beamed notes), shared by the filter chips and the + popup list; Key and Tempo
  match the inspector icons. Dragging updates the range live, filters the map,
  persists it and clears the filter from the model when the range becomes full; the
  chip itself lingers while hovered, then fades out over `NULL_FILTER_GRACE_MS`
  (1.5 s, `lib/filter-axes.ts`) after the pointer leaves and is removed at the end,
  so an overshoot can be dragged back; re-entering resets the timer and fade. On
  removal (including `×`), the surviving rows FLIP-translate into the freed slot
  and a visible chip leaves via a short fixed-position ghost fade. Old persisted Mode ranges that
  matched neither binary value are discarded on load.
- **External** — one **permanent** chip, never dismissed: it reads **Showing
  External** while `showExternal` is on and **Hiding External** while off, and
  clicking it (or **V**) toggles. Showing always refits the projection with
  externals included; there is no refit toggle.

---

## Hover preview and tooltip

- **Hover preview** (**M** toggles; the status bar's right-aligned **speaker icon**
  + volume slider, `#status-preview`) streams the
  track through `/api/audio/…`. A worker uses Mediabunny and WebCodecs to
  decode a short window ahead of playback. It loads compressed files up to
  16 MiB in one request and uses a bounded range cache for larger or unknown
  sizes. Web Audio schedules the buffers. Unsupported browsers and decoding
  failures fall back to native playback. The controller starts device setup
  during library loading. Selection, playlist and hover share one context
  that suspends after five idle seconds. Promoting a hover keeps its player.
  Foreground playback always has download priority: warming uses abortable
  `fetch()` prefetches into the HTTP cache (never extra media elements, which
  could disturb playback), one neighbour at a time. Neighbour warming is
  suspended while the previewed track buffers (and aborted on `waiting`), then
  once it is playing its closest map neighbours (`NEIGHBOR_PRELOAD_LIMIT`, from
  `model.embeddingPositions` with scope overrides) are fetched nearest-first so
  moving to an adjacent dot hits the browser cache; the same neighbours' structure
  rows are queued through `Controller._fetchStructure` so their preview starts at
  the detected section immediately. Background fetches are
  aborted as the preview moves, completed prefetches are remembered for the
  session, and playlist playback never warms them. If the browser blocks
  `play()` with `NotAllowedError`, the controller shows a sticky dismissible
  hint explaining that clicking, tapping or pressing a key enables preview
  audio and naming Safari's per-site Auto-Play setting (Settings → Websites →
  Auto-Play → Allow All Auto-Play). The context retries the blocked playback on
  the next click, keydown, pointerdown or touchstart, and the controller
  dismisses the hint once playback succeeds (or when the user closes it).
  **M** is owned by `CanvasInteractionController`, not
  `HotkeyManager` (`dispatch: false`): a bare tap toggles the preview, but **M +
  scroll** scales `model.previewVolume` instead and shows a cursor-adjacent **panel**
  with a level progress bar and a glass blur (`CanvasView.showVolumeHud`) — a scroll
  during the hold marks the gesture used, so the keyup does not also toggle the preview.
  Toggling it **on** auditions the track already under the pointer (so **M** works
  without moving the mouse); toggling it **off** stops playback.
  It seeks to the **detected drop** when the track has a
  cached structure row, else **from the start of the track** — `previewStartSeconds` in
  `lib/structure.ts` owns that choice. A **search hit** overrides that: the hit's
  best-matching AllMusicCaps segment centre (`model.searchSections`, a duration fraction)
  wins, so hovering a result auditions the part that actually matched the query.
  **W** cycles the preview between the sections the track actually has (drop →
  break → intro; **Shift+W** backward) and re-seeks; the intro seeks to `intro_start`
  (the detected audio start after lead-in silence), falling back to `0`.
  `model.previewTrackPath` / `model.previewSection` / `model.previewTime` are
  in-memory preview state, not persisted. **The selected track is the persistent
  preview**: with exactly one selected track and no hovered track, its preview plays
  (and resumes from its saved position after hovering another track auditions over
  it). Leaving a hovered dot/row, clearing hover, or leaving a result row falls back
  to the selected track instead of stopping audio. Active selection-playlist playback
  suppresses the selection fallback (`PlaylistCoordinator.blocksPreview`), and **M**
  off still stops everything.
- **A non-map hover source behaves like a track hover.** Hovering a search hit,
  Properties/playlist row, ranked inspector result row or cluster-tree row glows
  its dot (`canvas.hoverTarget`), auditions it, and shows the same info **card** a
  canvas hover would, anchored at its dot — so a result reads as "this track,
  here", not a detached list row. The controller owns the card fields through
  `_setHoverCard` / `_clearHoverCard`; `CanvasView.hoveredPath` owns the card
  anchor. The card sits above its dot centred horizontally; when the dot is off
  screen it sticks to the canvas edge in that dot's direction. The card follows
  the hovered row independent of the **M** hover-preview toggle; only the
  audition is gated by `hoverPreview`.
- Structure is **fetched lazily on first hover** (`/api/tracks/structure?paths=…`,
  silent, deduped per path) and cached on `model.trackStructure`. A missing row is
  the normal "not analysed yet" case; the preview keeps its fallback position and
  re-seeks to the drop if the fetch lands while the track is still auditioning
  (unless the user has already cycled to another section).
- The hover **tooltip** is a deliberately lightweight preview (`buildHoverPreview` +
  `renderHoverPreview`): a **title/artist header** (collapsing to the filename when
  metadata is missing), a row of quiet **colour-mode category tokens** (one per mode,
  each with its hue dot and the class at that mode's bloom range), and the **preview
  seekbar**. The rich card — location chips, Features and exploration — lives in the
  right-panel inspector for the selected track (`buildTooltip` + `renderTooltip`); see
  *Selected-track inspector*. The **seekbar** (`tt-seek`) is always rendered — the structure
  sections never render as chips: a timeline with mirrored **RMS amplitude bars**
  (`tt-seek-wave`, from the structure blob's normalised waveform), filled to the current
  position/duration with a **playhead** at the leading edge and a `pos / total` readout
  (`0:32 / 4:16`), and the cached structure sections (`intro 0:12–0:32`, `drop 1:04`,
  `break 3:12`) as markers; only the auditioned section's marker expands to its label,
  so the timeline stays legible. When the track is not auditioning the seekbar is **inactive**
  (`tt-seek-inactive`: dimmed, empty fill, playhead at the start, no label) rather than
  swapping to another layout. Its length is the
  `duration` the `/api/tracks/structure` response carries (probed from the file
  header, so no decode), falling back to the audio element's own duration until the
  fetch lands — but only for the track being auditioned. The fill, playhead, and readout
  are moved by `updateSeekProgress` on every audio `timeupdate`
  (the inspector card's re-render `key` carries the duration and play state but deliberately
  not the live position). The seekbar is **interactive in the inspector**
  (`CanvasView` delegates its mousedown to `onSeek`): clicking or dragging the
  track seeks the audition to that fraction and resumes playback, and hovering the
  track **highlights** it (`:hover`), so a paused/inactive timeline still reads as
  seekable. The card is re-queried on each drag move, since a seek rebuilds it.
  A **hotkey hint** (`tt-seek-hint`, `W seek · M mute ·
  M+scroll volume`) floats absolutely in the readout row's empty left space, so it sits
  beside the seekbar without reflowing the card. Every pill is the one `chip` component,
  parameterised by an optional **icon** and **label** around its **value**: the location
  tags are told apart by their glyph (the folder uses a **folder** glyph and the cluster
  a **tag** glyph), and the stat chips carry a **Tempo** / **Key** caption. A chip with
  a colour is **filled** (`chip-filled`; a nested folder gets a parent→own **gradient**,
  `dirTagColors`) with its text in the dark canvas colour for contrast. The
  **inspector puts the genre tags in the header** (`headerMeta`): the track's
  **Folder** and **Cluster** chips sit next to the BPM/key chips, with the folder/tag
  glyphs distinguishing them; a nested folder path mutes its parent prefix and
  emphasises the leaf folder name. The folder and cluster chips are navigation targets, so
  **S** / **H** / **F** act on them like a sidebar row. The compact hover preview
  keeps no location tags. The inspector (and the hover surfaces around it) carry no
  native browser `title` tooltips, which would overlap the custom card. BPM/key render as
  **chips** in the header (`TooltipBar.chip`) because a key or a BPM
  has no magnitude to bar; only the canonical value is shown, with competing estimates
  in a custom `.tt-info-tip` hover tip. The BPM and key
  chips are **filled** with the same colours as the tempo/key colour modes
  (`tempoColor` / `keyColor`), so the card reads with the map's palette. **Mode** is
  folded into the Key chip — `musical_key` already carries the major/minor suffix
  ("Am" = minor, "A" = major) — so it has no tooltip row of its own. Audio features
  (Energy, Dance) render as unipolar bars inside the same **Coordinates** block as the
  semantic axes, so the user-facing card does not expose the model split. The card has a
  **fixed width** (300 px) so rows wrap the same way for every track. `buildHoverPreview` / `buildTooltip` return a `key`; the canvas / inspector
  re-render the DOM only when that key changes, so pan/zoom and preview progress
  frames do not rebuild the card.

## Analysis panel (coverage + retrigger)

The right panel's **Analysis** section is the overview of what the pipeline has
produced per track, and the way to re-run one stage.

- `AnalysisCoordinator.fetchCoverage()` reads `/api/embeddings/status` (whole
  library) and renders one row per source (`SOURCE_ROWS` in `backend/embeddings/coverage.py`:
  Audio features, Rhythm, Structure, MAEST, MAEST layer-7, AllMusicCaps, MERT, Supervised;
  the optional layer-7/MERT rows appear only when enabled) as a determinate bar
  `done / total`; a pending count renders red. The payload is already one `sources[]`
  row per source in display order (`id`/`label`/`done`/`pending`/`failed`); the
  frontend maps the source id to its job kind via `SOURCE_STAGE` (`features`, `rhythm`,
  `structure` with retrigger, `maest`, `mert_l19` → `mert`, legacy `clap` → `clap`,
  `supervised`), so adding a source is a one-place backend change. The summary line is
  `fingerprinted / total`. This is how a missing **structure** row (no section
  timestamps) becomes visible. When the server reports MERT unavailable
  (`mert_model_ready === false`) the summary and MERT row show **MERT unavailable**
  with the error in the hover title.
- **Analyse selected (N)** appears in `#analysis-selection` while tracks are selected and
  queues missing stages only for those paths (`POST /api/embeddings/generate` with
  `paths: [...]`), so the user can narrow the set (folder/BPM/key/cluster/search) and iterate
  without re-running the whole library.
- Each retriggerable stage's coverage row reveals a **reload icon on hover**
  (`↻`, at the row's trailing edge) that POSTs `/api/embeddings/generate` with
  `stages: ["<kind>"]`, queueing only tracks missing that stage; a row that only
  shares a stage (Rhythm → features) or has no per-track stage (Supervised) has no
  icon. **Re-run all** stays a button below the bars and sends every stage with
  `force: true`. Every retrigger confirms first (`window.confirm`). The durable queue
  then reports progress in the status bar and the on-canvas pill as usual.
- **Broken files.** `AnalysisCoordinator.fetchProblems()` reads
  `/api/analysis/problems` (unfingerprinted tracks + per-path terminal job failures,
  including `ingest` lossless→MP3 transcode failures) and renders a collapsible
  **Broken files (N)** list under the coverage bars. A row click selects the track and
  fits the view to it; `↗` reveals its folder in Finder; `↻` retries just that track's
  failed stages (`POST /api/embeddings/generate` with `paths: [path]`, which restricts
  the enqueue to that track, including an `ingest` retry). This is where a damaged file
  that can never be analysed is found and dealt with.
- **Every long-running process must show progress.** The status bar and the canvas
  pill render the queue's per-stage counts and the library-wide `stage` phases; the
  overlay (`#loading-bar`) and the centre canvas pill (`_drawCenterStatusPill`) render
  a determinate bar when a count is known and an **indeterminate** one otherwise,
  so a phase with no iteration callback (the layout base phase) never looks stalled.

## Library rail, accounts and uploads

- **Rail states are explicit.** `#library-list` renders a loading skeleton, an
  error message with **Retry**, the owner-grouped library rows, or an empty-state
  copy — never a blank list that looks like "no libraries". The rail is always
  the narrow icon strip (library icons + account avatar); hovering it, focusing
  inside it, or opening its popouts widens it as an overlay (`--rail-expanded-width`)
  without reflowing the sidebar/canvas, revealing names, group headings, locks and
  row settings.
- **Popouts manage focus.** Settings and account popouts close on **Esc**,
  outside click, scroll/resize reposition; opening settings focuses the name
  input, closing returns focus to the gear/profile button. Rename and visibility
  show busy/disabled states and inline errors; visibility is a labelled switch
  (`role="switch"`), not an action verb.
- **Auth modal.** Log in / Sign up tabs use roving tabindex, arrow keys, and
  `aria-controls`; registration hints come from the server's `auth_rules`
  payload; inline errors set `aria-invalid` on the offending field; password
  fields have Show/Hide toggles; requests time out and can be cancelled by
  closing the dialog (the in-flight fetch aborts). Login confirms the response
  session and refreshes the rail in place — no full reload.
- **Uploads are non-blocking.** The chooser is a floating panel (`.upload-panel`,
  no scrim, rest of the UI interactive). **Start upload** closes it and opens the
  Status popout; the Status popout shows live progress,
  per-file reasons/retries, unfinished-session discard, and pause/resume. Cancel
  is destructive and confirms inline (**Confirm cancel** / **Keep uploading**).
  A 401/403 pauses for login and resumes the same job after authentication;
  expired sessions (404) and repeated 409 conflicts are bounded and retryable.
  Committed files are merged into the track list incrementally (debounced while
  `importedCount` grows) so new tracks and streaming draft dots appear without a
  full library reset; the terminal refresh updates folders and re-ensures the
  projection. The upload result correlates committed relpaths with failed
  `ingest`/transcode jobs (refreshed on ingest queue activity) and names the failed
  files with their errors, pointing to **Broken files** for retry.

## Folder head (analysis panel)

The Analysis panel's **Folder head** section (`#head-section`) is the trained head's
at-a-glance status plus its training and bundle actions.

- `HeadCoordinator.refreshHeadInfo()` reads `GET /api/supervised/head` and renders one
  `.head-info-row` per fact: **Trained/Imported** timestamp (the latter wins when a head
  was imported), **Folders** (`n_classes`), **Sources** (`input_sources`), **Input**
  (`in_dim`), **Match floor** (`match_percentile`), and **Run** (`run_id`). With no head
  installed it renders a single *No folder head yet — Train to learn your folder structure*
  hint. It is refetched on startup, after an import, and when the queue sees a `supervise`
  run drain (`AnalysisCoordinator.refreshQueueStatus` → `head.refreshHeadInfo`).
- **Train** sends the checked *Training folders* as `folders`; an empty selection means
  every **My library** root (the default) — external roots are only learned from when checked
  explicitly. The checkbox tree is the folder tree from `GET /api/folders`, fetched lazily when
  the `<details>` is opened — never on startup — and rendered as `.head-folder-row` rows with
  collapsible children. *All library folders* clears the selection. External roots are labelled
  `(external)`. The checked folders are mirrored onto `model.trainFolders` and persisted in
  `localStorage`, so a selection survives a reload. The queue disables Train while a `supervise`
  run is outstanding (`AnalysisCoordinator._syncApplyEnabled` → `head.syncTrainEnabled`).
- **Sort folder…** opens the head modal (`openModal("")`) so the folder-sorting workflow is
  discoverable without remembering the folder-row context menu.
- **Export / Import / Compare** are the head bundle tools, collapsed under *Archive & compare*.
  Export downloads the installed head; Import installs an uploaded bundle and re-projects the
  library (retrying once with `force=1` when the server refuses a head trained on different
  encoder versions, after a `confirm` explains the mismatch); Compare reports the shared folders
  and mean centroid cosine against an uploaded bundle. The `#head-note` line carries their results.
- A head missing centroids or match thresholds renders a warning row pointing at **Train**.

## Selected-track inspector

The rich track card is selection-driven in the right panel. Exactly one selected track
gives `InspectorView` a state and `InspectCoordinator` loads the nearest ranking and
AllMusicCaps descriptions; deselecting, multi-selecting or pressing the card's `×`/Esc
(the global deselect hotkey) clears it. `Controller._syncInspectorSelection` watches
`model.selected` and calls `InspectCoordinator.action("open", path)` / `"close"`.
The hover card is independent: moving across the map freely retargets the simple
preview, and canvas hover is never paused by the inspector.

In the inspector the folder tag, cluster tag and the key/BPM feature rows are
**navigation targets** (`data-hover-target`, `.tt-target`): hovering one glows the matching
dots and makes **S**/**H**/**F**/**Shift+S**/**Alt+S** act on that set, exactly like a sidebar row.
`InspectorView` delegates its `mouseover`/`mouseout` onto
`InspectorView.onHoverTarget` → `controller` → `canvas.hoverTarget`; see
`design-patterns.md` → *Navigation targets*.

`InspectCoordinator` (`coordinators/inspect-coordinator.ts`) owns the actions —
same seam as `SearchCoordinator`:

- **Mode toggle** — one button that flips the **distance filter** between *Nearest*
  (keep the closest tracks) and *Anti-track* (keep the furthest). It re-ranks the
  result list for the new direction; the slider is the main affordance and follows the
  toggle.
- **Distance-filter slider** — ranges 0–100 % and starts at 100 % (the whole
  library is visible). Narrowing keeps the nearest *proximity*% of the ranked library
  (or the furthest *proximity*% in anti-track mode), and hides the rest. It
  deliberately does **not** re-home the view, so adjusting the filter never yanks the
  camera. The full ranking is fetched once per anchor query (`…&all=1`, paths
  only, no scores), **pre-loaded when the track is selected** and cached, so a drag
  never hits the network; widening reveals exactly what the previous step hid
  (`Model.setProximityKeep`). A selection of more than one track passes its selected
  `paths` so the server ranks against the mean embedding vector (the same centroid
  math as `/api/tracks/centroid`); one or zero selected tracks use the single
  reference track. A selection change re-homes the filter around the new query
  (same-percent/rank mode, cached ranking, no fetch when the centroid query is
  unchanged; a failed re-home keeps the previous anchor); every selected track
  stays kept alongside the nearest slice, and closing the inspector or emptying the
  selection keeps the filter anchored to its last query. **A + scroll** (`adjust-proximity`)
  adjusts the filter percent (starting one from 100 %), anchored to the hovered track
  when one is under the pointer and otherwise to the active filter or selection; its
  shortcut is shown in the hover tooltip's seekbar hint and on the proximity chip's
  slider title. Over the map it is the **map-native proximity search**:
  the first scroll immediately runs the ranking around the hovered track and opens two
  pieces of chrome — an interactive slider beside the cursor (`#proximity-hud`, with a
  Nearest / Anti-track toggle) and a small pill anchored above the reference track's dot
  (`#proximity-anchor`), re-anchored each frame through pan/zoom/motion. Both read the
  same `InspectCoordinator` proximity state and disappear with the filter (100 %,
  chip `×`, Esc, or library switch); the `proximity` view-modifier chip stays the
  persistent readout/dismiss affordance. Drag steps are **throttled** (`PROXIMITY_THROTTLE_MS`): a burst
  applies the first step at once and the last on the trailing edge, so the filter
  still tracks the drag without the re-hide/"change" cascade running on every pointer
  move. A superseded step's async ranking result is dropped (`_proximitySeq`), and any
  other card action cancels the pending step. A failed pre-load is silent; the error
  is only shown when the slider actually needs the ranking.
  The filter is a `proximity` **view modifier** chip whose inline slider drives the
  same anchor path, so it survives inspection changes and focus moves; its `×` reveals
  every track it hid.
- **Nearest / Anti-track list** — the ranked rows for the toggle's current direction,
  fetched when the track is selected and again when the toggle flips. The list is
  **virtualized** (`renderSimilarWindow`: fixed 38 px rows, 8-row viewport) and
  **scroll-paged**: nearing the bottom fetches the next page with `offset=` (20 rows
  per request; the response's `total` sets `hasMore`), appending until exhausted.
- **Result row** — click focuses it: select alone (which re-opens the inspector on
  it), fit the view, audition it (only when hover preview is on). **Hovering** a row
  glows that track in the map (`{kind: "track", path}` hover target), shows the
  hover card anchored at its dot, and auditions it immediately, like a canvas
  hover. Leaving the inspector (`mouseleave`) or selecting another row clears the
  card and stops the audition.
- **Describe** — rendered alongside Navigate (flattened, no tabs): the wrapped pill
  list of zero-shot phrases AllMusicCaps ranks closest to the track
  (`GET /api/tracks/describe?path=…&limit=…`, fixed `DESCRIBE_LIMIT = 5`). Each term is a **search
  term**: clicking it runs it as a semantic query (`data-search-term` →
  `SearchView.setQuery` → `SearchCoordinator`), so the list is a way into the
  collection, not just a label. Phrases below the backend's similarity
  floor (`MIN_SIMILARITY`) are dropped, so the list stays short rather than padded
  with weak matches; the top phrase is always kept. A phrase localized to one of the
  track's cached segments (its best-matching excerpt) records the segment centre as a
  fraction of duration, but the chip shows no visible figure: hovering it reveals a
  small tooltip with the phrase strength, the nearest structure bookmark when known
  (`best segment near intro/drop/break`) and whether it is more specific than its
  neighbours.
  AllMusicCaps has no text decoder, so these are ranked candidates, not generated text:
  the expanded built-in bank (Genre, Mood, Density, Motion, Texture, Low-end,
  Instruments, Vocals, Use, Production) is extended with the library's cluster style
  labels. Single-track ranking adds local contrast against the track's nearest map
  neighbours (phrases shared with the neighbourhood lose their edge; phrases specific
  to this track rise) and greedily diversifies by phrase-vector similarity and facet,
  so synonyms and eight genre variants do not fill the list. Rows with positive local
  contrast carry a hover hint saying they are more specific than the nearest
  neighbours. The UI strips caption wrappers (`a techno track` → `techno`,
  `a track with saxophone` → `saxophone`, `a track with a sub-heavy low-end` →
  `sub-heavy low-end`) via `describeKeyword` in `lib/tooltip.ts`, while clicking still
  searches the full caption (`data-search-term` keeps the backend phrase). The fetch is lazy (a newly selected
  track loads it) and cached per path; the state carries the path and
  stale-sequence guard, so a late response for a previous track is never
  shown on the current inspector. The panel shows "Asking AllMusicCaps…" while
  loading and an inline error note on failure.
- **Coordinates** — the track's position on the contrastive semantic axes
  (`dark <-> bright`, …) plus the **audio features** (energy, danceability),
  rendered in one full-width Coordinates block as the same **bipolar tracks**:
  both pole names above a track with the leaning pole highlighted and a marker at
  the track's position, so the read is "leans this way, by this much" rather than a
  percentile a non-statistician has to decode; pole labels ellipsise rather than
  shrinking the track. Audio features use `low energy / high energy` and
  `not danceable / danceable` poles with the value as the percentile, running
  low → high left → right (positive wording on the right). Axis percentiles and
  segment positions are not printed inline; hovering a semantic axis bar shows only
  its percentile value (`98th percentile`), and an audio-feature bar its value. The block shows immediately with audio features and appends
  semantic axes when the describe fetch lands.
  Each axis is a difference of the two pole text embeddings, z-scored against a
  reference mean/std, and ranked by `|z| × reliability` (`AXES` in
  `embeddings/clap_describe.py`), so a non-discriminative axis does not crowd out the
  informative ones. Non-structural axes score the track's cached segments and keep the
  strongest `|z|` excerpt, so a section-specific concept is not averaged away; the
  localized row shows its segment badge (`at 20%`). Structural repetitive/static axes
  and pooled fallback rows have no badge. The positive pole sits on the left and
  percentile increases toward it, so the marker is placed at `100 − percentile`%. The
  marker position is relative to the reference library, not an absolute cosine.

Results are shown as title/artist plus clickable folder and cluster chips, resolved
against the loaded library (the endpoint returns only `path` + `score`; the score is
not displayed). The inspector shows a
"Searching…" note while a ranking is in flight and an inline error note when the
endpoint fails (e.g. no analysed tracks yet).
- **Steer** — directional search seeded by the selected track:
  `GET /api/tracks/steer?path=…&toward=…&away=…&alpha=…&k=5`. The backend encodes
  the text direction (contrast `unit(toward − away)` when both are given, otherwise
  the unit `toward` embedding), computes `unit(seed + alpha * direction)` in
  AllMusicCaps space and ranks with the same best-segment search index as `/api/search`,
  excluding the seed. The response also carries track-specific `suggestions`
  (`More bright`, …) derived from the calibrated coordinate axes' opposite pole;
  selecting a suggestion sends its `toward`/`away` prompts. `InspectCoordinator`
  owns the async patches (`patchSteer`, stale-sequence guarded) and `InspectorView`
  handles the input/Enter/suggestion/slider interactions.
