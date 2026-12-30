import "./theme.css";
import "./trackspace.css";

import Alpine from "alpinejs";
import htmx from "htmx.org";

import { Model } from "./model";
import {
  CanvasView,
  TagPanelView,
  PropertiesView,
  BatchView,
  StatusView,
  SearchView,
  ViewModifierView,
} from "./components";
import { Controller } from "./controller";
import {
  applyHotkeyLabels,
  hotkeyKey,
  hotkeyLabel,
  layoutShortcutOverlay,
  renderShortcutOverlay,
} from "./hotkeys";
import { Modal } from "./lib/dom";

window.htmx = htmx;

Alpine.start();

const model = new Model();
model.loadLS();

const canvas = new CanvasView(model);
const tagPanel = new TagPanelView(model, document.getElementById("tag-list")!);
const featuresPanel = new TagPanelView(
  model,
  document.getElementById("feature-list")!,
  "features",
);
const props = new PropertiesView(
  model,
  document.getElementById("properties-list")!,
);
const batch = new BatchView(model, document.getElementById("batch-list")!);
const status = new StatusView();
status.update(model);
const search = new SearchView(
  model,
  document.getElementById("search-panel")!,
);
const viewModifiers = new ViewModifierView(
  document.getElementById("view-modifiers")!,
);

const ctrl = new Controller(
  model,
  canvas,
  tagPanel,
  featuresPanel,
  props,
  batch,
  status,
  search,
  viewModifiers,
);
void ctrl.init();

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
  shortcuts.bind(() => shortcuts.close());
  const layout = () => layoutShortcutOverlay(shortcutList);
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
        if (shortcuts.isOpen()) {
          shortcuts.close();
        } else {
          shortcuts.open();
          layout();
        }
      },
      true,
    );
  }
}
