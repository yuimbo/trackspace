import "./theme.css";
import "./trackspace.css";

import Alpine from "alpinejs";
import htmx from "htmx.org";

import { Model } from "./model";
import {
  CanvasView,
  InspectorView,
  StatusView,
  SearchView,
  ViewModifierView,
} from "./components";
import { Controller } from "./controller";
import { LibraryCoordinator } from "./coordinators/library-coordinator";
import {
  applyHotkeyLabels,
  hotkeyKey,
  hotkeyLabel,
  layoutShortcutOverlay,
  renderShortcutOverlay,
} from "./hotkeys";
import { Modal } from "./lib/dom";
import { throttle } from "./lib/async";

window.htmx = htmx;

Alpine.start();

const model = new Model();
model.loadLS();

const canvas = new CanvasView(model);
const inspector = new InspectorView(
  model,
  document.getElementById("inspector-section")!,
);
const status = new StatusView();
status.update(model);
const search = new SearchView(
  model,
  document.getElementById("view-corner")!,
);
const viewModifiers = new ViewModifierView(
  document.getElementById("view-modifiers")!,
);

let library!: LibraryCoordinator;
const ctrl = new Controller(
  model,
  canvas,
  inspector,
  status,
  search,
  viewModifiers,
  () => library.refreshIngestProblems(),
);
// Resolve the active library before the controller starts its own fetches so
// every request/stream is scoped to it. Library clicks switch in place through
// Controller.switchLibrary instead of reloading the page.
const flushStatus = throttle(() => status.update(model), 100);
library = new LibraryCoordinator({
  onSelectLibrary: (id) => ctrl.switchLibrary(id),
  onRefreshTracks: (opts) => ctrl.refreshTracks(opts),
  onUploadProgress: (progress) => {
    model.uploadProgress = progress;
    void flushStatus.call();
  },
  onShowProgress: () => ctrl.showStatusPanel(),
});
library.bind();
void library.init().finally(() => {
  void ctrl.init();
});

const shortcutList = document.getElementById("shortcut-list")!;
renderShortcutOverlay(shortcutList);
applyHotkeyLabels();

const searchInput = document.getElementById("search-input") as HTMLInputElement | null;
if (searchInput) {
  searchInput.placeholder = `Search metadata or sound…  ${hotkeyLabel("focus-search")}`;
}

// F1 shortcuts overlay: the same Modal wiring gives Esc dismissal and makes the
// controller's modal guard disable map hotkeys while labels are visible.
const shortcuts = new Modal("shortcuts-overlay");
const shortcutsEl = shortcuts.el;
if (shortcutsEl) {
  const shortcutsToggle = document.getElementById("shortcuts-toggle");
  const layout = () => layoutShortcutOverlay(shortcutList);
  const syncToggle = () => {
    const open = shortcuts.isOpen();
    shortcutsToggle?.classList.toggle("active", open);
    shortcutsToggle?.setAttribute("aria-expanded", String(open));
  };
  const toggleShortcuts = () => {
    if (shortcuts.isOpen()) {
      shortcuts.close();
    } else {
      shortcuts.open();
      layout();
    }
    syncToggle();
  };
  shortcuts.bind(() => {
    shortcuts.close();
    syncToggle();
  });
  shortcutsToggle?.addEventListener("click", toggleShortcuts);
  window.addEventListener("resize", () => {
    if (shortcuts.isOpen()) layout();
  });
  const shortcutKey = hotkeyKey("toggle-shortcuts");
  if (shortcutKey) {
    document.addEventListener(
      "keydown",
      (e) => {
        if (
          e.key !== shortcutKey ||
          e.repeat ||
          e.metaKey ||
          e.ctrlKey ||
          e.altKey
        )
          return;
        e.preventDefault();
        toggleShortcuts();
      },
      true,
    );
  }
}
