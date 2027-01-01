import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Model, type HoverTarget, type Track } from "../model";
import { FolderTreeCoordinator } from "./folder-tree-coordinator";
import { setActiveLibraryId } from "../lib/library";

vi.mock("htmx.org", () => ({ default: { ajax: vi.fn() } }));
import htmx from "htmx.org";

// ─── Fakes ───────────────────────────────────────────────────

function makeTrack(over: Partial<Track> = {}): Track {
  return {
    path: "House/a.mp3",
    filename: "a.mp3",
    folder: "House",
    artist: "",
    title: "",
    ...over,
  };
}

function jsonResponse(body: unknown, ok = true): Response {
  return {
    ok,
    status: ok ? 200 : 500,
    statusText: ok ? "OK" : "Internal Server Error",
    json: () => Promise.resolve(body),
  } as Response;
}

const TREE_HTML = `
  <div class="folder-row" data-folder-path=".">
    <span class="folder-label" data-path=".">Library</span>
    <span data-folder-toggle>▾</span>
  </div>
  <div class="folder-children">
    <div class="folder-row" data-folder-path="House">
      <span class="folder-label" data-path="House">House</span>
      <span data-folder-toggle>▸</span>
    </div>
    <div class="folder-children" style="display:none"></div>
    <div class="folder-row" data-folder-path="Techno">
      <span class="folder-label" data-path="Techno">Techno</span>
      <span data-folder-toggle>▸</span>
    </div>
    <div class="folder-children" style="display:none"></div>
  </div>
`;

const SHELL_HTML = `
  <div id="toast-container"></div>
  <div id="folder-section">
    <div id="folder-tree">${TREE_HTML}</div>
  </div>
  <div id="root-drop-zone" class="hidden"></div>
  <div id="selected-folders-overlay" class="hidden"></div>
  <div id="root-add-modal" class="hidden">
    <input id="root-add-input" />
    <input type="checkbox" id="root-add-external" />
    <button id="root-add-ok"></button>
    <button id="root-add-cancel"></button>
  </div>
  <button id="btn-add-root"></button>
`;

interface Harness {
  model: Model;
  canvas: ReturnType<typeof makeCanvas>;
  renameFolder: ReturnType<typeof vi.fn>;
  onRootsChanged: ReturnType<typeof vi.fn>;
  onImprintRoot: ReturnType<typeof vi.fn>;
  onFolderExclusionToggle: ReturnType<typeof vi.fn>;
  isPointerBusy: ReturnType<typeof vi.fn>;
  runCanvasAction: ReturnType<typeof vi.fn>;
  coord: FolderTreeCoordinator;
  fetchSpy: ReturnType<typeof vi.fn>;
  refreshProjection: ReturnType<typeof vi.fn>;
  onSearchTerm: ReturnType<typeof vi.fn>;
  onClusterResolution: ReturnType<typeof vi.fn>;
  onClusterResolutionEnd: ReturnType<typeof vi.fn>;
}

function makeCanvas() {
  return {
    hoveredIdx: -1,
    hoverTarget: null as HoverTarget | null,
    hoveredBloomTrack: null as Track | null,
    scheduleDraw: vi.fn(),
  };
}

function makeHarness(routes: (url: string) => unknown = () => ({})): Harness {
  const model = new Model();
  const canvas = makeCanvas();
  const renameFolder = vi.fn();
  const onRootsChanged = vi.fn(async () => {});
  const onImprintRoot = vi.fn();
  const onFolderExclusionToggle = vi.fn((prefix: string) => {
    if (model.folderSubtreeFullyExcluded(prefix)) {
      model.revealFolderSubtree(prefix);
    } else {
      model.hideFolderTree(prefix);
    }
    model.saveLS();
  });
  const isPointerBusy = vi.fn(() => false);
  const refreshProjection = vi.fn();
  const runCanvasAction = vi.fn();
  const onSearchTerm = vi.fn();
  const onClusterResolution = vi.fn((idx: number) => {
    const list = model.clusterResolutions;
    if (list.length) model.clusterResolution = list[Math.min(idx, list.length - 1)];
  });
  const onClusterResolutionEnd = vi.fn();
  const coord = new FolderTreeCoordinator({
    model,
    canvas,
    isPointerBusy,
    renameFolder,
    onRootsChanged,
    onImprintRoot,
    onFolderExclusionToggle,
    refreshProjection,
    runCanvasAction,
    onSearchTerm,
    onClusterResolution,
    onClusterResolutionEnd,
  });
  coord.bind();
  const fetchSpy = vi.fn((input: RequestInfo | URL, _init?: RequestInit) =>
    Promise.resolve(jsonResponse(routes(String(input)))),
  );
  vi.stubGlobal("fetch", fetchSpy);
  return {
    model,
    canvas,
    renameFolder,
    onRootsChanged,
    onImprintRoot,
    onFolderExclusionToggle,
    isPointerBusy,
    runCanvasAction,
    coord,
    fetchSpy,
    refreshProjection,
    onSearchTerm,
    onClusterResolution,
    onClusterResolutionEnd,
  };
}

const $tree = () => document.getElementById("folder-tree")!;
const $overlay = () => document.getElementById("selected-folders-overlay")!;
const row = (path: string) =>
  $tree().querySelector<HTMLElement>(
    `.folder-row[data-folder-path="${path}"]`,
  )!;
const label = (path: string) =>
  $tree().querySelector<HTMLElement>(`.folder-label[data-path="${path}"]`)!;
const childrenOf = (path: string) =>
  row(path).nextElementSibling as HTMLElement;

function click(el: Element, init: MouseEventInit = {}): void {
  el.dispatchEvent(new MouseEvent("click", { bubbles: true, ...init }));
}

function mouseenter(el: Element): void {
  el.dispatchEvent(new MouseEvent("mouseenter"));
}

function mouseleave(el: Element): void {
  el.dispatchEvent(new MouseEvent("mouseleave"));
}

beforeEach(() => {
  document.body.innerHTML = SHELL_HTML;
  vi.mocked(htmx.ajax).mockReset();
  vi.mocked(htmx.ajax).mockResolvedValue(undefined as never);
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

// ─── Refresh / HTMX ────────────────────────────────────────

describe("FolderTreeCoordinator refresh", () => {
  it("requests the partial with active folder params", async () => {
    const { model, coord } = makeHarness();
    model.folder = "House";
    await coord.refresh();
    expect(htmx.ajax).toHaveBeenCalledTimes(1);
    const [verb, url, opts] = vi.mocked(htmx.ajax).mock.calls[0];
    expect(verb).toBe("get");
    expect(String(url)).toContain("/partials/folder-tree?");
    expect(String(url)).toContain("active=House");
    expect(String(url)).toContain("active_folders=House");
    expect(String(url)).toContain("pending_rename=");
    expect(opts).toMatchObject({ target: "#folder-tree", swap: "innerHTML" });
  });

  it("scopes the HTMX refresh URL to the active library", async () => {
    setActiveLibraryId("lib-alice");
    try {
      const { coord } = makeHarness();
      await coord.refresh();
      const url = String(vi.mocked(htmx.ajax).mock.calls[0][1]);
      expect(url).toContain("/partials/folder-tree?");
      expect(url).toContain("library=lib-alice");
    } finally {
      setActiveLibraryId(null);
    }
  });

  it("uses the root marker when no folder is focused", async () => {
    const { coord } = makeHarness();
    await coord.refresh();
    const url = String(vi.mocked(htmx.ajax).mock.calls[0][1]);
    expect(url).toContain("active=.");
  });

  it("redraws with the canvas receiver on folder enter and leave", async () => {
    vi.useFakeTimers();
    const { canvas, coord } = makeHarness();
    const scheduleGlowDraw = vi.fn();
    Object.assign(canvas, { scheduleGlowDraw });
    await coord.refresh();
    mouseenter(row("House"));
    mouseleave(row("House"));
    vi.advanceTimersByTime(100);
    expect(scheduleGlowDraw.mock.contexts).toEqual([canvas, canvas]);
    vi.useRealTimers();
  });

  it("rebinds row hover after the swap", async () => {
    vi.useFakeTimers();
    const { canvas, coord } = makeHarness();
    await coord.refresh();
    mouseenter(row("House"));
    expect(canvas.hoverTarget).toEqual({ kind: "folder", prefix: "House" });
    expect(canvas.scheduleDraw).toHaveBeenCalled();
    mouseleave(row("House"));
    vi.advanceTimersByTime(100);
    expect(canvas.hoverTarget).toBeNull();
    vi.useRealTimers();
  });

  it("restores manually opened folders after a swap", async () => {
    const { coord } = makeHarness();
    // Open House manually, then swap in fresh HTML where its children are closed.
    click(row("House").querySelector("[data-folder-toggle]")!);
    expect(childrenOf("House").style.display).toBe("block");
    vi.mocked(htmx.ajax).mockImplementation(async () => {
      $tree().innerHTML = TREE_HTML;
      return undefined as never;
    });
    await coord.refresh();
    expect(childrenOf("House").style.display).toBe("block");
  });

  it("starts an inline rename when the partial asks for it", async () => {
    const { coord } = makeHarness();
    vi.mocked(htmx.ajax).mockImplementation(async () => {
      $tree().innerHTML = `
        <div class="folder-row" data-folder-path="House">
          <span class="folder-label" data-path="House" data-start-rename>House</span>
        </div>`;
      return undefined as never;
    });
    await coord.refresh();
    expect(
      $tree().querySelector("input.folder-rename-input"),
    ).not.toBeNull();
  });
});

// ─── Toggle ───────────────────────────────────────────────

describe("FolderTreeCoordinator toggle", () => {
  it("closes an open folder row", () => {
    const {  } = makeHarness();
    childrenOf("House").style.display = "block";
    click(row("House").querySelector("[data-folder-toggle]")!);
    expect(childrenOf("House").style.display).toBe("none");
  });

  it("opens a closed folder row", () => {
    const {  } = makeHarness();
    childrenOf("House").style.display = "none";
    click(row("House").querySelector("[data-folder-toggle]")!);
    expect(childrenOf("House").style.display).toBe("block");
  });
});

// ─── Label activation ─────────────────────────────────────

describe("FolderTreeCoordinator label activation", () => {
  it("plain click focuses the folder and selects only its tracks", () => {
    const { model } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
    ]);
    click(label("House"));
    expect(model.folder).toBe("House");
    expect([...model.selected]).toEqual(["House/a.mp3"]);
  });

  it("cmd/ctrl click adds the folder's tracks to the selection", () => {
    const { model } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
    ]);
    model.selected.add("Techno/b.mp3");
    click(label("House"), { ctrlKey: true });
    expect([...model.selected].sort()).toEqual(["House/a.mp3", "Techno/b.mp3"]);
    expect(model.folder).toBe("House");
  });

  it("shift click selects the folder range from the anchor", () => {
    const { model } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
    ]);
    click(label("."));
    click(label("Techno"), { shiftKey: true });
    expect([...model.selected].sort()).toEqual([
      "House/a.mp3",
      "Techno/b.mp3",
    ]);
    expect(model.folder).toBe("Techno");
  });

  it("alt click excludes the folder subtree through the chip-pushing callback", () => {
    const { model, onFolderExclusionToggle } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
    ]);
    click(label("House"), { altKey: true });
    expect(model.hiddenFolderPrefixes.has("House")).toBe(true);
    expect(onFolderExclusionToggle).toHaveBeenCalledWith("House");
  });

  it("alt click toggles a fully excluded folder subtree back into view", () => {
    const { model } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
    ]);
    click(label("House"), { altKey: true });
    expect(model.hiddenFolderPrefixes.has("House")).toBe(true);
    click(label("House"), { altKey: true });
    expect(model.hiddenFolderPrefixes.has("House")).toBe(false);
  });

  it("skips create rows and collapsed branches in shift-click ranges", () => {
    const { model } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Hidden/c.mp3", folder: "Hidden" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
    ]);
    $tree().innerHTML = `
      <div class="folder-row" data-folder-path=".">
        <span class="folder-label" data-path=".">Library</span>
      </div>
      <div class="folder-children" style="display:block">
        <div class="folder-row" data-folder-path="House">
          <span class="folder-label" data-path="House">House</span>
        </div>
        <div class="folder-row folder-row-create"></div>
        <div class="folder-children" style="display:none">
          <div class="folder-row folder-row-create"></div>
          <div class="folder-row" data-folder-path="Hidden">
            <span class="folder-label" data-path="Hidden">Hidden</span>
          </div>
        </div>
        <div class="folder-row" data-folder-path="Techno">
          <span class="folder-label" data-path="Techno">Techno</span>
        </div>
      </div>`;
    click(label("House"));
    click(label("Techno"), { shiftKey: true });
    expect([...model.selected].sort()).toEqual([
      "House/a.mp3",
      "Techno/b.mp3",
    ]);
  });

  it("ignores the second click of a double-click activation", () => {
    const { model } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
    ]);
    model.folder = "Techno";
    click(label("House"), { detail: 2 });
    expect(model.folder).toBe("Techno");
    expect([...model.selected]).toEqual([]);
  });

  it("ignores external label clicks while externals are hidden", () => {
    const { model } = makeHarness();
    model.showExternal = false;
    model.folder = "House";
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "ext/b.mp3", folder: "ext" }),
    ]);
    $tree().innerHTML = `
      <div class="folder-section-external">
        <div class="folder-row folder-row-external" data-folder-path="ext"
             data-root-id="ext" data-root-role="external" data-root-abs="/music/ext">
          <span class="folder-label" data-path="ext">ext</span>
        </div>
      </div>`;
    click(label("ext"));
    expect(model.folder).toBe("House");
    expect([...model.selected]).toEqual([]);
  });

  it("activates a folder label from the keyboard", () => {
    const { model } = makeHarness();
    model.setAllTracks([makeTrack({ path: "House/a.mp3", folder: "House" })]);
    label("House").dispatchEvent(
      new KeyboardEvent("keydown", { key: "Enter", bubbles: true }),
    );
    expect(model.folder).toBe("House");
    expect([...model.selected]).toEqual(["House/a.mp3"]);
  });
});

// ─── Read-only user port ──────────────────────────────────

describe("FolderTreeCoordinator read-only user port", () => {
  it("hides admin-only folder-row actions from the action popout", async () => {
    const { model, coord } = makeHarness();
    model.readOnly = true;
    await coord.refresh();
    mouseenter(row("House"));
    const actions = document.getElementById("folder-actions")!;
    const ids = Array.from(
      actions.querySelectorAll<HTMLElement>("[data-folder-action]"),
    ).map((b) => b.dataset.folderAction);
    expect(ids).toEqual([
      "focus-folder",
      "isolate-selection",
      "fit-view",
      "exclude-selection",
    ]);
  });

  it("hides root role, imprint and remove actions on root rows", async () => {
    const { model, coord } = makeHarness();
    model.readOnly = true;
    model.showExternal = true;
    $tree().innerHTML = `
      <div class="folder-section-external">
        <div class="folder-row folder-row-external" data-folder-path="ext"
             data-root-id="ext" data-root-abs="/music/ext" data-root-role="external">
          <span class="folder-label" data-path="ext">ext</span>
        </div>
      </div>`;
    await coord.refresh();
    mouseenter(row("ext"));
    const actions = document.getElementById("folder-actions")!;
    const ids = Array.from(
      actions.querySelectorAll<HTMLElement>("[data-folder-action]"),
    ).map((b) => b.dataset.folderAction);
    expect(ids).not.toContain("role");
    expect(ids).not.toContain("imprint");
    expect(ids).not.toContain("remove");
    expect(ids).toContain("focus-folder");
  });

  it("strips cached New folder rows and disables root drags when read-only", async () => {
    const { model, coord } = makeHarness();
    $tree().innerHTML = `
      <div class="folder-row" data-folder-path="r1" data-root-id="r1"
           data-root-abs="/music/lib" data-root-role="library">
        <span class="folder-label" data-path="r1">lib</span>
      </div>
      <div class="folder-children" style="display:block">
        <div class="folder-row folder-row-create">
          <span class="folder-add-btn" data-parent="">+ New folder</span>
        </div>
      </div>`;
    await coord.refresh();
    expect($tree().querySelector(".folder-row-create")).toBeNull();
    const rootRow = row("r1");
    expect(rootRow.draggable).toBe(true);

    model.readOnly = true;
    coord.syncWritability();
    expect(rootRow.draggable).toBe(false);
  });

  it("ignores rename and root-removal gestures when read-only", async () => {
    const { model, coord, renameFolder, onRootsChanged, fetchSpy } =
      makeHarness(() => ({ ok: true }));
    const confirm = vi.fn(() => true);
    vi.stubGlobal("confirm", confirm);
    model.readOnly = true;
    $tree().innerHTML = `
      <div class="folder-row" data-folder-path="r1" data-root-id="r1"
           data-root-abs="/music/lib" data-root-role="library">
        <span class="folder-label" data-path="r1">lib</span>
      </div>
      <div class="folder-children" style="display:block"></div>`;
    await coord.refresh();

    label("r1").dispatchEvent(new MouseEvent("dblclick", { bubbles: true }));
    expect($tree().querySelector("input.folder-rename-input")).toBeNull();

    const rootRow = row("r1");
    rootRow.dispatchEvent(new Event("dragstart", { bubbles: true }));
    rootRow.dispatchEvent(
      new MouseEvent("dragend", { bubbles: true, clientX: 900, clientY: 900 }),
    );
    await new Promise((r) => setTimeout(r, 0));

    const urls = fetchSpy.mock.calls.map(([u]) => String(u));
    expect(urls.filter((u) => /\/(?:api\/folders|api\/roots)\//.test(u))).toEqual([]);
    expect(renameFolder).not.toHaveBeenCalled();
    expect(onRootsChanged).not.toHaveBeenCalled();
    expect(confirm).not.toHaveBeenCalled();
  });
});

// ─── Inline rename ───────────────────────────────────────

describe("FolderTreeCoordinator inline rename", () => {
  it("commits a rename on Enter", () => {
    const { renameFolder } = makeHarness();
    label("House").dispatchEvent(new MouseEvent("dblclick", { bubbles: true }));
    const input = $tree().querySelector<HTMLInputElement>(
      "input.folder-rename-input",
    )!;
    input.value = "Deep House";
    input.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Enter", bubbles: true }),
    );
    expect(renameFolder).toHaveBeenCalledWith("House", "Deep House");
  });

  it("cancels a rename on Escape", () => {
    const { renameFolder } = makeHarness();
    label("House").dispatchEvent(new MouseEvent("dblclick", { bubbles: true }));
    const input = $tree().querySelector<HTMLInputElement>(
      "input.folder-rename-input",
    )!;
    input.value = "Deep House";
    input.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
    );
    expect(renameFolder).not.toHaveBeenCalled();
    expect(label("House")).not.toBeNull();
  });

  it("does not rename when the name is unchanged", () => {
    const { renameFolder } = makeHarness();
    label("House").dispatchEvent(new MouseEvent("dblclick", { bubbles: true }));
    const input = $tree().querySelector<HTMLInputElement>(
      "input.folder-rename-input",
    )!;
    input.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Enter", bubbles: true }),
    );
    expect(renameFolder).not.toHaveBeenCalled();
  });
});

// ─── Subfolder creation ──────────────────────────────────

describe("FolderTreeCoordinator subfolder creation", () => {
  it("retries on a name collision and opens a rename", async () => {
    let creates = 0;
    const { fetchSpy, coord } = makeHarness((url) => {
      if (url.startsWith("/api/folders/create")) {
        creates++;
        return creates === 1
          ? { ok: false, error: "Already exists" }
          : { ok: true, path: "House/New folder 2" };
      }
      return {};
    });
    await coord.refresh();
    mouseenter(row("House"));
    const action = document.querySelector<HTMLElement>(
      "#folder-actions [data-folder-action='add-subfolder']",
    )!;
    expect(action).toBeTruthy();
    click(action);
    await vi.waitFor(() => expect(creates).toBe(2));
    const urls = fetchSpy.mock.calls.map(([u]) => String(u));
    expect(urls.filter((u) => u.startsWith("/api/folders/create"))).toHaveLength(2);
    const refreshUrl = String(vi.mocked(htmx.ajax).mock.calls.at(-1)![1]);
    expect(refreshUrl).toContain("pending_rename=House%2FNew+folder+2");
  });
});

// ─── Highlights ─────────────────────────────────────────

describe("FolderTreeCoordinator highlights", () => {
  it("glows rows containing selected tracks and auto-opens ancestors", () => {
    const { model, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
    ]);
    model.selected.add("House/a.mp3");
    coord.updateHighlights();
    expect(row("House").classList.contains("folder-sel")).toBe(true);
    expect(row("Techno").classList.contains("folder-sel")).toBe(false);
    expect(childrenOf("House").style.display).toBe("block");
  });

  it("closes auto-opened folders that lost their selection", () => {
    const { model, coord } = makeHarness();
    model.setAllTracks([makeTrack({ path: "House/a.mp3", folder: "House" })]);
    model.selected.add("House/a.mp3");
    coord.updateHighlights();
    expect(childrenOf("House").style.display).toBe("block");
    model.selected.clear();
    coord.updateHighlights();
    expect(childrenOf("House").style.display).toBe("none");
  });

  it("keeps manually opened folders open without selection", () => {
    const { model, coord } = makeHarness();
    model.setAllTracks([makeTrack({ path: "House/a.mp3", folder: "House" })]);
    childrenOf("House").style.display = "none";
    click(row("House").querySelector("[data-folder-toggle]")!);
    coord.updateHighlights();
    expect(childrenOf("House").style.display).toBe("block");
  });

  it("glows a hovered track's folders without auto-opening or closing them", () => {
    const { model, coord, canvas } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
    ]);
    childrenOf("House").style.display = "none";
    childrenOf("Techno").style.display = "none";
    canvas.hoveredIdx = 0;
    coord.updateHighlights();
    expect(childrenOf("House").style.display).toBe("none");
    expect(row("House").classList.contains("folder-sel")).toBe(true);

    canvas.hoveredIdx = 1;
    coord.updateHighlights();
    expect(childrenOf("House").style.display).toBe("none");
    expect(childrenOf("Techno").style.display).toBe("none");
    expect(row("Techno").classList.contains("folder-sel")).toBe(true);
    expect(row("House").classList.contains("folder-sel")).toBe(false);
  });

  it("ranks sibling branches by selected descendants and restores ties and cleared selections", () => {
    const { model, coord } = makeHarness();
    const house = row("House");
    const techno = row("Techno");
    const subtree = techno.nextElementSibling!;
    const parent = house.parentElement!;
    const create = document.createElement("div");
    create.className = "folder-row folder-row-create";
    parent.prepend(create);
    const paths = ["Techno/Deep/a.mp3", "House/b.mp3", "Techno/c.mp3"];
    model.setAllTracks(paths.map(path => makeTrack({ path, folder: path.slice(0, path.lastIndexOf("/")) })));
    for (const [index, path] of paths.entries()) {
      model.selected.add(path);
      coord.updateHighlights();
      expect(parent.firstElementChild).toBe(create);
      expect(create.nextElementSibling).toBe(index === 1 ? house : techno);
      expect(techno.nextElementSibling).toBe(subtree);
    }
    model.selected.clear();
    coord.updateHighlights();
    expect(create.nextElementSibling).toBe(house);
    expect(techno.nextElementSibling).toBe(subtree);
  });

  it("updates ancestor totals as the empty library fills in place", () => {
    const { model, coord } = makeHarness();
    model.setAllTracks([]);
    coord.updateHighlights();
    const count = () => row("House").querySelector(".selected-row-count")?.textContent;
    expect(count()).toBe("");
    model.appendTracks([makeTrack({ path: "House/Deep/a.mp3", folder: "House/Deep" })]);
    coord.updateHighlights();
    expect(count()).toBe("1");
    model.appendTracks([makeTrack({ path: "House/b.mp3", folder: "House" })]);
    coord.updateHighlights();
    expect(count()).toBe("2");
  });

  it("shows selected/total counts on folder rows", () => {
    const { model, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "House/b.mp3", folder: "House" }),
      makeTrack({ path: "Techno/c.mp3", folder: "Techno" }),
    ]);
    model.selected.add("House/a.mp3");
    coord.updateHighlights();
    const count = (path: string) =>
      row(path).querySelector(".selected-row-count")?.textContent;
    expect(count(".")).toBe("1/3");
    expect(count("House")).toBe("1/2");
    expect(count("Techno")).toBe("1");
    expect(
      row("House").querySelector(".count-total")?.textContent,
    ).toBe("2");
    expect(
      row("House").querySelector(".count-selected")?.textContent,
    ).toBe("1");
    expect(row("House").querySelector(".count-sep")?.textContent).toBe("/");
    expect(row("Techno").querySelector(".count-selected")).toBeNull();
  });

  it("counts only currently visible tracks in row totals", () => {
    const { model, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "House/b.mp3", folder: "House" }),
      makeTrack({ path: "Techno/c.mp3", folder: "Techno" }),
    ]);
    model.selected.add("House/a.mp3");
    model.viewRules = [
      {
        id: "vm-1",
        kind: "filters",
        label: "Hide House/b",
        matches: (t) => t.path !== "House/b.mp3",
      },
    ];
    coord.updateHighlights();
    const count = (path: string) =>
      row(path).querySelector(".selected-row-count")?.textContent;
    expect(count(".")).toBe("1/2");
    expect(count("House")).toBe("1/1");
    expect(count("Techno")).toBe("1");

    model.hideFolderTree("Techno");
    coord.updateHighlights();
    expect(count(".")).toBe("1/1");
    expect(count("House")).toBe("1/1");
    expect(count("Techno")).toBe("");
  });

  it("marks a fully excluded folder", () => {
    const { model, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
    ]);
    model.hideFolderTree("House");
    coord.updateHighlights();
    expect(row("House").classList.contains("folder-fully-excluded")).toBe(true);
    expect(row("Techno").classList.contains("folder-fully-excluded")).toBe(false);
  });

  it("reveals a focused folder in the tree", () => {
    const { model, coord } = makeHarness();
    model.setAllTracks([makeTrack({ path: "House/a.mp3", folder: "House" })]);
    childrenOf("House").style.display = "none";
    coord.revealFolder("House");
    expect(childrenOf("House").style.display).toBe("block");
    // Manually revealed, so auto-close leaves it alone even without selection.
    model.selected.add("House/a.mp3");
    coord.updateHighlights();
    model.selected.clear();
    coord.updateHighlights();
    expect(childrenOf("House").style.display).toBe("block");
  });
});

// ─── Active labels + overlay ─────────────────────────────

describe("FolderTreeCoordinator active labels and overlay", () => {
  it("marks the focused folder label active only while tracks are selected", () => {
    const { model, coord } = makeHarness();
    model.folder = "House";
    model.selected.add("House/a.mp3");
    coord.syncActiveLabels();
    expect(label("House").classList.contains("active")).toBe(true);
    expect(label("Techno").classList.contains("active")).toBe(false);
    model.selected.clear();
    coord.syncActiveLabels();
    expect(label("House").classList.contains("active")).toBe(false);
  });

  it("renders the selected-folders overlay sorted by count", () => {
    const { model, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "House/b.mp3", folder: "House" }),
      makeTrack({ path: "Techno/c.mp3", folder: "Techno" }),
    ]);
    model.selected.add("House/a.mp3");
    model.selected.add("House/b.mp3");
    model.selected.add("Techno/c.mp3");
    coord.syncActiveLabels();
    expect($overlay().classList.contains("hidden")).toBe(false);
    const labels = $overlay().querySelectorAll(".folder-label");
    expect(labels).toHaveLength(2);
    const counts = $overlay().querySelectorAll(".selected-row-count");
    expect(counts).toHaveLength(2);
    expect(counts[0].textContent).toBe("2");
    expect(counts[1].textContent).toBe("1");
  });

  it("renders folders hierarchically, sorting siblings by prevalence", () => {
    const { model, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House/Latin" }),
      makeTrack({ path: "House/b.mp3", folder: "House/Latin/Deep" }),
      makeTrack({ path: "House/c.mp3", folder: "House/Disco" }),
      makeTrack({ path: "Techno/d.mp3", folder: "Techno" }),
      makeTrack({ path: "Ambient/e.mp3", folder: "Ambient" }),
    ]);
    for (const p of [
      "House/a.mp3",
      "House/b.mp3",
      "House/c.mp3",
      "Techno/d.mp3",
      "Ambient/e.mp3",
    ])
      model.selected.add(p);
    coord.syncActiveLabels();
    const rows = [...$overlay().querySelectorAll<HTMLElement>(".folder-row")];
    const labels = rows.map(
      (r) =>
        `${r.querySelector(".folder-label")?.textContent} (${r.querySelector(".selected-row-count")?.textContent}) @${r.style.paddingLeft || "0px"}`,
    );
    expect(labels).toEqual([
      "House (3) @0px",
      "Latin (2) @10px",
      "Deep (1) @20px",
      "Disco (1) @10px",
      "Ambient (1) @0px",
      "Techno (1) @0px",
    ]);
  });

  it("hides the overlay when nothing is selected", () => {
    const { model, coord } = makeHarness();
    model.setAllTracks([makeTrack({ path: "House/a.mp3", folder: "House" })]);
    coord.syncActiveLabels();
    expect($overlay().classList.contains("hidden")).toBe(true);
    expect($overlay().innerHTML).toBe("");
  });

  it("adds a BPMs tab and groups the selection by rounded tempo", () => {
    const { model, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House", bpm: 127.6 }),
      makeTrack({ path: "House/b.mp3", folder: "House", bpm: 128.4 }),
      makeTrack({ path: "Techno/c.mp3", folder: "Techno", bpm: 140.2 }),
    ]);
    for (const p of ["House/a.mp3", "House/b.mp3", "Techno/c.mp3"])
      model.selected.add(p);
    coord.syncActiveLabels();
    const tabs = [...$overlay().querySelectorAll("[data-overlay-tab]")];
    expect(tabs.map((t) => t.getAttribute("data-overlay-tab"))).toEqual([
      "folders",
      "bpms",
      "descriptions",
    ]);
    (tabs[1] as HTMLElement).click();
    const labels = $overlay().querySelectorAll(".folder-label");
    expect(labels).toHaveLength(2);
    expect(labels[0].textContent).toContain("128 BPM");
    expect($overlay().querySelectorAll(".selected-row-count")[0].textContent).toBe("2");
    expect(labels[1].textContent).toContain("140 BPM");
  });

  it("hovers and selects a non-folder class row", () => {
    const { model, coord, canvas } = makeHarness();
    const am = {
      tempo: 0.5,
      key: 0.25,
      mode: 0,
      energy: 0.5,
      danceability: 0.5,
    };
    const cm = { ...am, key: 0 };
    model.setAllTracks([
      makeTrack({
        path: "House/a.mp3",
        folder: "House",
        musical_key: "Am",
        audio_features: am,
      }),
      makeTrack({
        path: "Techno/b.mp3",
        folder: "Techno",
        musical_key: "Am",
        audio_features: am,
      }),
      makeTrack({
        path: "House/c.mp3",
        folder: "House",
        musical_key: "Cm",
        audio_features: cm,
      }),
    ]);
    for (const p of ["House/a.mp3", "Techno/b.mp3", "House/c.mp3"])
      model.selected.add(p);
    coord.syncActiveLabels();
    (
      $overlay().querySelector("[data-overlay-tab='keys']") as HTMLElement
    ).click();
    const rowEl = $overlay().querySelector(".folder-row") as HTMLElement;
    rowEl.dispatchEvent(new MouseEvent("mouseenter"));
    expect(canvas.hoverTarget).toMatchObject({
      kind: "paths",
      paths: ["House/a.mp3", "Techno/b.mp3"],
    });
    rowEl.click();
    expect([...model.selected]).toEqual(["House/a.mp3", "Techno/b.mp3"]);
  });

  it("merges BPM rows as the tempo bloom widens", () => {
    const { model, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House", bpm: 127 }),
      makeTrack({ path: "House/b.mp3", folder: "House", bpm: 129 }),
    ]);
    model.selected.add("House/a.mp3");
    model.selected.add("House/b.mp3");
    model.bloomRanges.tempo = 1;
    coord.syncActiveLabels();
    (
      $overlay().querySelector("[data-overlay-tab='bpms']") as HTMLElement
    ).click();
    const labels = $overlay().querySelectorAll(".folder-label");
    expect(labels).toHaveLength(1);
    expect(labels[0].textContent).toContain("127–129 BPM");
    expect($overlay().querySelector(".selected-row-count")?.textContent).toBe("2");
    expect(
      ($overlay().querySelector(".folder-swatch") as HTMLElement).style.background,
    ).toContain("linear-gradient");
  });

  it("loads top descriptions for the selection when the Descriptions tab is clicked", async () => {
    const { model, coord, fetchSpy, onSearchTerm } = makeHarness((url) => {
      if (url === "/api/tracks/describe") {
        return {
          ok: true,
          results: [
            { text: "a deep house track", facet: "Genre", score: 0.42 },
          ],
          described: 2,
          total_tracks: 3,
        };
      }
      return {};
    });
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
      makeTrack({ path: "House/c.mp3", folder: "House" }),
    ]);
    for (const p of ["House/a.mp3", "Techno/b.mp3", "House/c.mp3"])
      model.selected.add(p);
    coord.syncActiveLabels();
    (
      $overlay().querySelector("[data-overlay-tab='descriptions']") as HTMLElement
    ).click();
    expect($overlay().querySelector(".selection-description-note")?.textContent).toContain(
      "Asking AllMusicCaps",
    );
    await vi.waitFor(() =>
      expect($overlay().querySelector(".selection-description-row")).not.toBeNull(),
    );
    const call = fetchSpy.mock.calls.find(([u]) => u === "/api/tracks/describe")!;
    const init = call[1] as RequestInit;
    expect(init.method).toBe("POST");
    expect(JSON.parse(String(init.body))).toEqual({
      paths: ["House/a.mp3", "House/c.mp3", "Techno/b.mp3"],
      limit: 8,
    });
    const row = $overlay().querySelector<HTMLElement>(
      ".selection-description-row",
    )!;
    expect(row.querySelector(".selection-description-text")?.textContent).toBe(
      "a deep house track",
    );
    expect($overlay().querySelector(".selection-description-summary")?.textContent).toBe(
      "2 of 3 tracks AllMusicCaps-indexed",
    );
    row.click();
    expect(onSearchTerm).toHaveBeenCalledWith("a deep house track");
  });

  it("shows a selection-description error inline", async () => {
    const { model, coord } = makeHarness((url) => {
      if (url === "/api/tracks/describe") {
        return { ok: false, error: "AllMusicCaps model is still loading" };
      }
      return {};
    });
    model.setAllTracks([makeTrack({ path: "House/a.mp3", folder: "House" })]);
    model.selected.add("House/a.mp3");
    coord.syncActiveLabels();
    (
      $overlay().querySelector("[data-overlay-tab='descriptions']") as HTMLElement
    ).click();
    await vi.waitFor(() =>
      expect(
        $overlay().querySelector(".selection-description-note.error")?.textContent,
      ).toBe("AllMusicCaps model is still loading"),
    );
  });

  it("lists clusters with their names", () => {
    const { model, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
    ]);
    model.clusterAssignments.set("House/a.mp3", 3);
    model.clusterAssignments.set("Techno/b.mp3", 3);
    model.clusterNames.set(3, "Deep House");
    model.selected.add("House/a.mp3");
    model.selected.add("Techno/b.mp3");
    coord.syncActiveLabels();
    (
      $overlay().querySelector("[data-overlay-tab='clusters']") as HTMLElement
    ).click();
    const labels = $overlay().querySelectorAll(".folder-label");
    expect(labels).toHaveLength(1);
    expect(labels[0].textContent).toContain("Deep House");
    expect($overlay().querySelector(".selected-row-count")?.textContent).toBe("2");
  });

  it("shows a nested cluster tree filtered to prevalent selection clusters", () => {
    const { model, coord, canvas } = makeHarness();
    const tracks = Array.from({ length: 20 }, (_, i) =>
      makeTrack({ path: `t${i}.mp3`, folder: "House" }),
    );
    model.setAllTracks(tracks);
    model.clusterResolutions = [0.4, 1.5];
    model.clusterResolution = 1.5;
    model.clusterTree = [
      {
        resolution: 0.4,
        cluster: 1,
        name: "Root",
        size: 20,
        overlap: 20,
        children: [
          {
            resolution: 1.5,
            cluster: 3,
            name: "Deep House / House",
            size: 12,
            overlap: 12,
            children: [],
          },
          {
            resolution: 1.5,
            cluster: 4,
            name: "Techno",
            size: 7,
            overlap: 7,
            children: [],
          },
          {
            resolution: 1.5,
            cluster: 5,
            name: "Hidden",
            size: 1,
            overlap: 1,
            children: [],
          },
        ],
      },
    ];
    const coarse = new Map<string, number>();
    const fine = new Map<string, number>();
    for (let i = 0; i < 20; i++) {
      coarse.set(`t${i}.mp3`, 1);
      fine.set(`t${i}.mp3`, i < 12 ? 3 : i < 19 ? 4 : 5);
      model.selected.add(`t${i}.mp3`);
    }
    model.clusterLevelAssignments.set(0.4, coarse);
    model.clusterLevelAssignments.set(1.5, fine);
    model.clusterAssignments = fine;
    model.clusterNames.set(3, "Deep House / House");
    model.clusterNames.set(4, "Techno");
    model.clusterNames.set(5, "Hidden");
    coord.syncActiveLabels();
    (
      $overlay().querySelector("[data-overlay-tab='clusters']") as HTMLElement
    ).click();
    const rows = [...$overlay().querySelectorAll<HTMLElement>(".folder-row")];
    const labels = rows.map(
      (r) =>
        `${r.querySelector(".folder-label")?.textContent} (${r.querySelector(".selected-row-count")?.textContent}) @${r.style.paddingLeft || "0px"}`,
    );
    expect(labels).toEqual([
      "Root (20) @0px",
      "Deep House / House (12) @10px",
      "Techno (7) @10px",
    ]);
    rows[1].dispatchEvent(new MouseEvent("mouseenter"));
    expect(canvas.hoverTarget).toEqual({
      kind: "cluster",
      id: 3,
      resolution: 1.5,
    });
  });

  it("drives cluster granularity from the overlay Clusters tab slider", () => {
    const { model, coord, onClusterResolution, onClusterResolutionEnd } =
      makeHarness();
    model.clustersAvailable = true;
    model.clusterResolutions = [0.4, 1.5, 3.0];
    model.clusterResolution = 1.5;
    model.clusterAssignments.set("House/a.mp3", 1);
    model.clusterNames.set(1, "Deep House");
    model.setAllTracks([makeTrack({ path: "House/a.mp3", folder: "House" })]);
    model.selected.add("House/a.mp3");
    coord.syncActiveLabels();
    (
      $overlay().querySelector("[data-overlay-tab='clusters']") as HTMLElement
    ).click();
    const slider = $overlay().querySelector<HTMLInputElement>(
      ".selected-overlay-granularity input[type='range']",
    )!;
    expect(slider).not.toBeNull();
    expect(slider.value).toBe("1");
    expect(slider.max).toBe("2");
    slider.value = "2";
    slider.dispatchEvent(new Event("input"));
    expect(onClusterResolution).toHaveBeenCalledWith(2);
    expect(model.clusterResolution).toBe(3.0);
    slider.dispatchEvent(new Event("change"));
    expect(onClusterResolutionEnd).toHaveBeenCalled();
  });
});

// ─── Hover ──────────────────────────────────────────────

describe("FolderTreeCoordinator hover", () => {
  it("sets and clears the hovered folder prefix", async () => {
    vi.useFakeTimers();
    const { canvas, coord } = makeHarness();
    await coord.refresh();
    mouseenter(row("House"));
    expect(canvas.hoverTarget).toEqual({ kind: "folder", prefix: "House" });
    mouseleave(row("House"));
    vi.advanceTimersByTime(150);
    expect(canvas.hoverTarget).toBeNull();
    vi.useRealTimers();
  });

  it("does not clear a newer hover target claimed by another surface", async () => {
    vi.useFakeTimers();
    const { canvas, coord } = makeHarness();
    await coord.refresh();
    mouseenter(row("House"));
    mouseleave(row("House"));
    // Moving from the folder tree to another surface within the grace period:
    // that surface's target must survive the folder tree's pending clear.
    const other: HoverTarget = { kind: "track", path: "House/a.mp3" };
    canvas.hoverTarget = other;
    vi.advanceTimersByTime(150);
    expect(canvas.hoverTarget).toBe(other);
    vi.useRealTimers();
  });

  it("opens and closes the hovered folder with ArrowRight and ArrowLeft", async () => {
    vi.useFakeTimers();
    const { canvas, coord } = makeHarness();
    await coord.refresh();
    mouseenter(row("House"));
    expect(canvas.hoverTarget).toEqual({ kind: "folder", prefix: "House" });
    expect(childrenOf("House").style.display).toBe("none");
    document.dispatchEvent(
      new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }),
    );
    expect(childrenOf("House").style.display).toBe("block");
    document.dispatchEvent(
      new KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true }),
    );
    expect(childrenOf("House").style.display).toBe("none");
    vi.useRealTimers();
  });

  it("moves a cursor over the visible tree rows without selecting, and selects on Space", async () => {
    const { model, coord, canvas } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
    ]);
    await coord.refresh();
    mouseenter(row("House"));
    document.dispatchEvent(
      new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true }),
    );
    expect(model.selected).toEqual(new Set());
    expect(canvas.hoverTarget).toEqual({ kind: "folder", prefix: "Techno" });
    document.dispatchEvent(
      new KeyboardEvent("keydown", { key: "ArrowUp", bubbles: true }),
    );
    expect(model.selected).toEqual(new Set());
    expect(canvas.hoverTarget).toEqual({ kind: "folder", prefix: "House" });

    label("House").dispatchEvent(
      new KeyboardEvent("keydown", { key: " ", bubbles: true, cancelable: true }),
    );
    expect(model.selected).toEqual(new Set(["House/a.mp3"]));
    expect(canvas.hoverTarget).toEqual({ kind: "folder", prefix: "House" });
  });

  it("keeps the hover while a canvas drag is active", async () => {
    const { canvas, coord, isPointerBusy } = makeHarness();
    await coord.refresh();
    isPointerBusy.mockReturnValue(true);
    mouseenter(row("House"));
    canvas.hoverTarget = { kind: "folder", prefix: "House" };
    mouseleave(row("House"));
    expect(canvas.hoverTarget).toEqual({ kind: "folder", prefix: "House" });
  });
});

// ─── Action popout ─────────────────────────────────────

describe("FolderTreeCoordinator action popout", () => {
  it("shows a toolbar with a hotkey badge for the hovered row", async () => {
    const { coord } = makeHarness();
    await coord.refresh();
    mouseenter(row("House"));
    const actions = document.getElementById("folder-actions")!;
    expect(actions.classList.contains("hidden")).toBe(false);
    expect(actions.querySelector("[title]")).toBeNull();
    const select = actions.querySelector(
      "[data-folder-action='focus-folder']",
    ) as HTMLElement;
    expect(select.querySelector("kbd")!.textContent).toBe("F");
    const isolate = actions.querySelector(
      "[data-folder-action='isolate-selection']",
    ) as HTMLElement;
    expect(isolate.querySelector("kbd")!.textContent).toBe("s");
    const reveal = actions.querySelector(
      "[data-folder-action='reveal']",
    ) as HTMLElement;
    expect(reveal.querySelector("kbd")!.textContent).toBe("O");
  });

  it("runs a canvas action from the popout", async () => {
    const { coord, runCanvasAction } = makeHarness();
    await coord.refresh();
    mouseenter(row("House"));
    (
      document.querySelector(
        "#folder-actions [data-folder-action='isolate-selection']",
      ) as HTMLElement
    ).click();
    expect(runCanvasAction).toHaveBeenCalledWith("isolate-selection");
  });

  it("hides the popout when the pointer leaves the row", async () => {
    vi.useFakeTimers();
    const { coord } = makeHarness();
    await coord.refresh();
    mouseenter(row("House"));
    mouseleave(row("House"));
    vi.advanceTimersByTime(200);
    expect(
      document.getElementById("folder-actions")!.classList.contains("hidden"),
    ).toBe(true);
    vi.useRealTimers();
  });

  it("keeps canvas hover across the gap into the popout", async () => {
    vi.useFakeTimers();
    const { canvas, coord } = makeHarness();
    await coord.refresh();
    mouseenter(row("House"));
    row("House").dispatchEvent(
      new MouseEvent("mouseleave", { relatedTarget: document.body }),
    );
    $tree().dispatchEvent(new MouseEvent("mouseleave"));
    vi.advanceTimersByTime(50);
    const actions = document.getElementById("folder-actions")!;
    expect(canvas.hoverTarget).toEqual({ kind: "folder", prefix: "House" });
    expect(actions.classList.contains("hidden")).toBe(false);
    actions.dispatchEvent(new MouseEvent("mouseenter"));
    vi.advanceTimersByTime(200);
    expect(canvas.hoverTarget).toEqual({ kind: "folder", prefix: "House" });
    expect(actions.classList.contains("hidden")).toBe(false);
    vi.useRealTimers();
  });

  it("clears canvas hover after the grace when leaving for good", async () => {
    vi.useFakeTimers();
    const { canvas, coord } = makeHarness();
    await coord.refresh();
    mouseenter(row("House"));
    row("House").dispatchEvent(
      new MouseEvent("mouseleave", { relatedTarget: document.body }),
    );
    $tree().dispatchEvent(new MouseEvent("mouseleave"));
    vi.advanceTimersByTime(200);
    expect(canvas.hoverTarget).toBeNull();
    expect(
      document.getElementById("folder-actions")!.classList.contains("hidden"),
    ).toBe(true);
    vi.useRealTimers();
  });

  it("offers New subfolder on non-leaf folder rows", async () => {
    const { coord } = makeHarness();
    await coord.refresh();
    mouseenter(row("House"));
    expect(
      document.querySelector(
        "#folder-actions [data-folder-action='add-subfolder']",
      ),
    ).not.toBeNull();
  });

  it("closes the popout on Escape", async () => {
    const { coord } = makeHarness();
    await coord.refresh();
    mouseenter(row("House"));
    const actions = document.getElementById("folder-actions")!;
    expect(actions.classList.contains("hidden")).toBe(false);
    document.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
    );
    expect(actions.classList.contains("hidden")).toBe(true);
  });

  it("opens from a focused folder row with Shift+F10 or the ContextMenu key", async () => {
    const { coord } = makeHarness();
    await coord.refresh();
    const houseLabel = label("House");
    houseLabel.focus();
    houseLabel.dispatchEvent(
      new KeyboardEvent("keydown", {
        key: "F10",
        shiftKey: true,
        bubbles: true,
        cancelable: true,
      }),
    );
    const actions = document.getElementById("folder-actions")!;
    expect(actions.classList.contains("hidden")).toBe(false);
    expect(actions.getAttribute("role")).toBe("menu");
    expect(document.activeElement).toBe(
      actions.querySelector("[data-folder-action='focus-folder']"),
    );
    expect(houseLabel.getAttribute("aria-expanded")).toBe("true");

    document.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
    );
    expect(actions.classList.contains("hidden")).toBe(true);
    expect(document.activeElement).toBe(houseLabel);

    const technoLabel = label("Techno");
    technoLabel.focus();
    technoLabel.dispatchEvent(
      new KeyboardEvent("keydown", {
        key: "ContextMenu",
        bubbles: true,
        cancelable: true,
      }),
    );
    expect(actions.classList.contains("hidden")).toBe(false);
    expect(document.activeElement).toBe(
      actions.querySelector("[data-folder-action='focus-folder']"),
    );
  });

  it("navigates the menu with arrow keys, Home/End, and skips disabled items", async () => {
    const { model, coord } = makeHarness();
    $tree().innerHTML = `
      <div class="folder-section-external">
        <div class="folder-row folder-row-external" data-folder-path="ext"
             data-root-id="ext" data-root-abs="/music/ext" data-root-role="external">
          <span class="folder-label" data-path="ext" tabindex="0">ext</span>
        </div>
      </div>`;
    await coord.refresh();
    const extLabel = label("ext");
    extLabel.focus();
    extLabel.dispatchEvent(
      new KeyboardEvent("keydown", {
        key: "F10",
        shiftKey: true,
        bubbles: true,
        cancelable: true,
      }),
    );
    const actions = document.getElementById("folder-actions")!;
    const enabled = Array.from(
      actions.querySelectorAll<HTMLButtonElement>(".folder-action-btn:not(:disabled)"),
    );
    // Externals are hidden: only "Show external tracks" is enabled.
    expect(enabled.map((b) => b.dataset.folderAction)).toEqual(["show-external"]);
    expect(document.activeElement).toBe(enabled[0]);
    enabled[0].dispatchEvent(
      new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true }),
    );
    expect(document.activeElement).toBe(enabled[0]);

    // Restore externals to get a fully enabled menu (root row actions).
    model.showExternal = true;
    document.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
    );
    extLabel.focus();
    extLabel.dispatchEvent(
      new KeyboardEvent("keydown", {
        key: "ContextMenu",
        bubbles: true,
        cancelable: true,
      }),
    );
    const btns = Array.from(
      actions.querySelectorAll<HTMLButtonElement>(".folder-action-btn:not(:disabled)"),
    );
    expect(document.activeElement).toBe(btns[0]);
    const key = (k: string) =>
      (document.activeElement as HTMLElement).dispatchEvent(
        new KeyboardEvent("keydown", { key: k, bubbles: true, cancelable: true }),
      );
    key("ArrowDown");
    expect(document.activeElement).toBe(btns[1]);
    key("ArrowUp");
    expect(document.activeElement).toBe(btns[0]);
    key("ArrowUp");
    expect(document.activeElement).toBe(btns[btns.length - 1]);
    key("Home");
    expect(document.activeElement).toBe(btns[0]);
    key("End");
    expect(document.activeElement).toBe(btns[btns.length - 1]);
  });

  it("closes the menu with Tab and returns focus to the folder label", async () => {
    const { coord } = makeHarness();
    await coord.refresh();
    const houseLabel = label("House");
    houseLabel.focus();
    houseLabel.dispatchEvent(
      new KeyboardEvent("keydown", {
        key: "F10",
        shiftKey: true,
        bubbles: true,
        cancelable: true,
      }),
    );
    const actions = document.getElementById("folder-actions")!;
    const focused = document.activeElement as HTMLElement;
    focused.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Tab", bubbles: true, cancelable: true }),
    );
    expect(actions.classList.contains("hidden")).toBe(true);
    expect(document.activeElement).toBe(houseLabel);
  });

  it("reaches Imprint structure from the keyboard and returns focus to the menu row", async () => {
    const { model, onImprintRoot, coord } = makeHarness();
    model.showExternal = true;
    $tree().innerHTML = `
      <div class="folder-section-external">
        <div class="folder-row folder-row-external" data-folder-path="ext"
             data-root-id="ext" data-root-abs="/music/ext" data-root-role="external">
          <span class="folder-label" data-path="ext" tabindex="0">ext</span>
        </div>
      </div>`;
    await coord.refresh();
    const extLabel = label("ext");
    let openerAtOpen: Element | null = null;
    onImprintRoot.mockImplementation(() => {
      openerAtOpen = document.activeElement;
    });
    extLabel.focus();
    extLabel.dispatchEvent(
      new KeyboardEvent("keydown", {
        key: "F10",
        shiftKey: true,
        bubbles: true,
        cancelable: true,
      }),
    );
    const actions = document.getElementById("folder-actions")!;
    const imprint = actions.querySelector<HTMLButtonElement>(
      "[data-folder-action='imprint']",
    )!;
    imprint.click();
    expect(onImprintRoot).toHaveBeenCalledWith("/music/ext");
    expect(actions.classList.contains("hidden")).toBe(true);
    expect(openerAtOpen).toBe(extLabel);
  });
});

// ─── Roots ─────────────────────────────────────────────

describe("FolderTreeCoordinator roots", () => {
  it("opens the add-root modal prefilled on a Finder drop (role is explicit)", async () => {
    const { onRootsChanged, fetchSpy } = makeHarness(() => ({
      ok: true,
      changed: true,
    }));
    const ev = new Event("drop", { bubbles: true, cancelable: true });
    Object.assign(ev, {
      dataTransfer: {
        files: [{ path: "/music/root" }],
        getData: () => "",
      },
    });
    document.getElementById("folder-section")!.dispatchEvent(ev);

    // The drop no longer adds silently: it opens the modal with the path filled, so
    // the user picks the role (a dropped download may be External, not library).
    const input = document.getElementById("root-add-input") as HTMLInputElement;
    expect(input.value).toBe("/music/root");
    expect(
      document.getElementById("root-add-modal")!.classList.contains("hidden"),
    ).toBe(false);
    expect(
      fetchSpy.mock.calls.map(([u]) => String(u)),
    ).not.toContain("/api/roots/add");

    (document.getElementById("root-add-external") as HTMLInputElement).checked =
      true;
    document.getElementById("root-add-ok")!.click();
    await vi.waitFor(() => expect(onRootsChanged).toHaveBeenCalled());
    const addCall = fetchSpy.mock.calls.find(
      ([u]) => String(u) === "/api/roots/add",
    );
    expect(JSON.parse((addCall![1] as RequestInit).body as string)).toEqual({
      path: "/music/root",
      role: "external",
    });
  });

  it("does not overwrite typed text with the clipboard prefill", async () => {
    vi.stubGlobal("navigator", {
      clipboard: { readText: () => Promise.resolve("/music/clip") },
    });
    makeHarness();
    const input = document.getElementById("root-add-input") as HTMLInputElement;
    document.getElementById("btn-add-root")!.click();
    input.value = "/typed/path";
    await new Promise((r) => setTimeout(r, 0));
    expect(input.value).toBe("/typed/path");
  });

  it("never opens the legacy root modal on the shared user port", async () => {
    const { model, coord, fetchSpy } = makeHarness();
    model.readOnly = true;
    await coord.refresh();

    document.getElementById("btn-add-root")!.click();
    expect(
      document.getElementById("root-add-modal")!.classList.contains("hidden"),
    ).toBe(true);

    const ev = new Event("drop", { bubbles: true, cancelable: true });
    Object.assign(ev, {
      dataTransfer: { files: [{ path: "/music/root" }], getData: () => "" },
    });
    document.getElementById("folder-section")!.dispatchEvent(ev);
    expect(
      document.getElementById("root-add-modal")!.classList.contains("hidden"),
    ).toBe(true);
    const urls = fetchSpy.mock.calls.map(([u]) => String(u));
    expect(urls.filter((u) => u.includes("/api/roots/add"))).toHaveLength(0);
  });

  it("ignores a drop without an absolute path", () => {
    const { onRootsChanged, fetchSpy } = makeHarness();
    const ev = new Event("drop", { bubbles: true, cancelable: true });
    Object.assign(ev, {
      dataTransfer: { files: [], getData: () => "relative/path" },
    });
    document.getElementById("folder-section")!.dispatchEvent(ev);
    expect(onRootsChanged).not.toHaveBeenCalled();
    const urls = fetchSpy.mock.calls.map(([u]) => String(u));
    expect(urls.filter((u) => u.includes("/api/roots/add"))).toHaveLength(0);
  });

  it("ignores an internal root drag released as a Finder drop", async () => {
    const { coord, onRootsChanged, fetchSpy } = makeHarness(() => ({ ok: true }));
    const rootRow = document.createElement("div");
    rootRow.className = "folder-row";
    rootRow.dataset.rootId = "r1";
    $tree().appendChild(rootRow);
    await coord.refresh();
    // Start an internal root drag, then drop it back on the sidebar.
    rootRow.dispatchEvent(new Event("dragstart", { bubbles: true }));
    const ev = new Event("drop", { bubbles: true, cancelable: true });
    Object.assign(ev, {
      dataTransfer: { files: [], getData: () => "" },
      clientX: 10,
      clientY: 10,
    });
    document.getElementById("folder-section")!.dispatchEvent(ev);
    // The cancel is a no-op: no add-root request.
    const urls = fetchSpy.mock.calls.map(([u]) => String(u));
    expect(urls.filter((u) => u.includes("/api/roots/add"))).toHaveLength(0);
    expect(onRootsChanged).not.toHaveBeenCalled();
  });

  it("confirms before removing a root dragged outside the sidebar", async () => {
    const confirm = vi.fn(() => true);
    vi.stubGlobal("confirm", confirm);
    const { coord, onRootsChanged, fetchSpy } = makeHarness(() => ({ ok: true }));
    const rootRow = document.createElement("div");
    rootRow.className = "folder-row";
    rootRow.dataset.rootId = "r1";
    $tree().appendChild(rootRow);
    await coord.refresh();
    rootRow.dispatchEvent(new Event("dragstart", { bubbles: true }));
    // The drop zone is revealed while a root is dragged.
    expect(
      document.getElementById("root-drop-zone")!.classList.contains("hidden"),
    ).toBe(false);
    rootRow.dispatchEvent(
      new MouseEvent("dragend", { bubbles: true, clientX: 900, clientY: 900 }),
    );
    expect(confirm).toHaveBeenCalled();
    await vi.waitFor(() => expect(onRootsChanged).toHaveBeenCalled());
    const urls = fetchSpy.mock.calls.map(([u]) => String(u));
    expect(urls).toContain("/api/roots/remove");
  });

  it("keeps the root when the removal confirm is dismissed", async () => {
    vi.stubGlobal("confirm", vi.fn(() => false));
    const { coord, onRootsChanged, fetchSpy } = makeHarness(() => ({ ok: true }));
    const rootRow = document.createElement("div");
    rootRow.className = "folder-row";
    rootRow.dataset.rootId = "r1";
    $tree().appendChild(rootRow);
    await coord.refresh();
    rootRow.dispatchEvent(new Event("dragstart", { bubbles: true }));
    rootRow.dispatchEvent(
      new MouseEvent("dragend", { bubbles: true, clientX: 900, clientY: 900 }),
    );
    const urls = fetchSpy.mock.calls.map(([u]) => String(u));
    expect(urls).not.toContain("/api/roots/remove");
    expect(onRootsChanged).not.toHaveBeenCalled();
  });

  it("removes a root from its row's action popout", async () => {
    vi.stubGlobal("confirm", vi.fn(() => true));
    const { coord, onRootsChanged, fetchSpy } = makeHarness(() => ({ ok: true }));
    $tree().innerHTML = `
      <div class="folder-row" data-folder-path="r1" data-root-id="r1"
           data-root-abs="/music/lib" data-root-role="library">
        <span class="folder-label" data-path="r1">lib</span>
      </div>`;
    await coord.refresh();
    mouseenter(row("r1"));
    const actions = document.getElementById("folder-actions")!;
    const btn = actions.querySelector(
      "[data-folder-action='remove']",
    ) as HTMLElement;
    expect(btn.classList.contains("danger")).toBe(true);
    expect(btn.previousElementSibling?.classList.contains("folder-action-sep")).toBe(true);
    btn.click();
    await vi.waitFor(() => expect(onRootsChanged).toHaveBeenCalled());
    const urls = fetchSpy.mock.calls.map(([u]) => String(u));
    expect(urls).toContain("/api/roots/remove");
  });

  it("refreshes the library when toggling a root's role", async () => {
    const { onRootsChanged, fetchSpy, coord } = makeHarness(() => ({ ok: true }));
    $tree().innerHTML = `
      <div class="folder-row" data-folder-path="r1" data-root-id="r1"
           data-root-abs="/music/lib" data-root-role="library">
        <span class="folder-label" data-path="r1">lib</span>
      </div>`;
    await coord.refresh();
    mouseenter(row("r1"));
    const btn = document.querySelector(
      "#folder-actions [data-folder-action='role']",
    ) as HTMLElement;
    btn.click();
    await vi.waitFor(() => expect(onRootsChanged).toHaveBeenCalled());
    const call = fetchSpy.mock.calls.find(
      ([u]) => String(u) === "/api/roots/role",
    );
    expect(JSON.parse((call![1] as RequestInit).body as string)).toEqual({
      root_id: "r1",
      role: "external",
    });
  });

  it("prefills the imprint target from an external root's action popout", async () => {
    const { onImprintRoot, coord } = makeHarness();
    $tree().innerHTML = `
      <div class="folder-row folder-row-external" data-folder-path="r1"
           data-root-id="r1" data-root-abs="/music/ext" data-root-role="external">
        <span class="folder-label" data-path="r1">ext</span>
      </div>`;
    await coord.refresh();
    mouseenter(row("r1"));
    const btn = document.querySelector(
      "#folder-actions [data-folder-action='imprint']",
    ) as HTMLElement;
    btn.click();
    expect(onImprintRoot).toHaveBeenCalledWith("/music/ext");
  });

  it("projects onto a folder inside an External root from its right-click popout", async () => {
    const { model, onImprintRoot, coord } = makeHarness();
    model.showExternal = true;
    $tree().innerHTML = `
      <div class="folder-section-external">
        <div class="folder-row folder-row-external" data-folder-path="ext"
             data-root-id="ext" data-root-abs="/music/ext" data-root-role="external">
          <span class="folder-label" data-path="ext">ext</span>
        </div>
        <div class="folder-children" style="display:block">
          <div class="folder-row" data-folder-path="ext/Techno">
            <span class="folder-label" data-path="ext/Techno">Techno</span>
          </div>
        </div>
      </div>`;
    await coord.refresh();
    const sub = $tree().querySelector<HTMLElement>(
      '[data-folder-path="ext/Techno"]',
    )!;
    sub.dispatchEvent(
      new MouseEvent("contextmenu", { bubbles: true, cancelable: true }),
    );
    const actions = document.getElementById("folder-actions")!;
    expect(actions.classList.contains("hidden")).toBe(false);
    const item = actions.querySelector<HTMLElement>(
      "[data-folder-action='project-here']",
    )!;
    expect(item.dataset.folderActionPath).toBe("/music/ext/Techno");
    item.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    expect(onImprintRoot).toHaveBeenCalledWith("/music/ext/Techno");
  });

  it("greys the projection item and offers to show externals while hidden", async () => {
    const { model, coord } = makeHarness();
    $tree().innerHTML = `
      <div class="folder-section-external">
        <div class="folder-row folder-row-external" data-folder-path="ext"
             data-root-id="ext" data-root-abs="/music/ext" data-root-role="external">
          <span class="folder-label" data-path="ext">ext</span>
        </div>
      </div>`;
    await coord.refresh();
    const row = $tree().querySelector<HTMLElement>('[data-folder-path="ext"]')!;
    row.dispatchEvent(
      new MouseEvent("contextmenu", { bubbles: true, cancelable: true }),
    );
    const actions = document.getElementById("folder-actions")!;
    const project = actions.querySelector<HTMLButtonElement>(
      "[data-folder-action='project-here']",
    )!;
    expect(project.disabled).toBe(true);
    const show = actions.querySelector<HTMLElement>(
      "[data-folder-action='show-external']",
    )!;
    show.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    expect(model.showExternal).toBe(true);
  });

  it("opens the row action popout on library rows without project-here", async () => {
    const { coord } = makeHarness();
    await coord.refresh();
    const ev = new MouseEvent("contextmenu", { bubbles: true, cancelable: true });
    row("House").dispatchEvent(ev);
    expect(ev.defaultPrevented).toBe(true);
    const actions = document.getElementById("folder-actions")!;
    expect(actions.classList.contains("hidden")).toBe(false);
    expect(actions.querySelector("[data-folder-action='project-here']")).toBeNull();
  });

  it("heals a chart missing external positions after a tree swap", async () => {
    const { model, coord, refreshProjection } = makeHarness();
    model.embeddingsReady = true;
    model.setAllTracks([makeTrack({ path: "ext/t.mp3", folder: "ext" })]);
    // The tree reveals an external root the chart was fetched without.
    $tree().innerHTML = `
      <div class="folder-row" data-folder-path="ext"
           data-root-role="external" data-root-id="ext">
        <span class="folder-label" data-path="ext">ext</span>
      </div>`;
    await coord.refresh();
    expect(model.externalRootIds.has("ext")).toBe(true);
    expect(refreshProjection).toHaveBeenCalled();
  });

  it("does not heal when every external track already has a position", async () => {
    const { model, coord, refreshProjection } = makeHarness();
    model.embeddingsReady = true;
    model.setAllTracks([makeTrack({ path: "ext/t.mp3", folder: "ext" })]);
    model.embeddingPositions = new Map([["ext/t.mp3", { x: 0, y: 0 }]]);
    $tree().innerHTML = `
      <div class="folder-row" data-folder-path="ext"
           data-root-role="external" data-root-id="ext">
        <span class="folder-label" data-path="ext">ext</span>
      </div>`;
    await coord.refresh();
    expect(model.externalRootIds.has("ext")).toBe(true);
    expect(refreshProjection).not.toHaveBeenCalled();
  });
});
