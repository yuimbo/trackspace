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
  renderShortcutList,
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
  document.getElementById("search-modal")!,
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

renderShortcutList(document.getElementById("shortcut-list")!);
applyHotkeyLabels();

const searchInput = document.getElementById("search-input") as HTMLInputElement | null;
if (searchInput) {
  searchInput.placeholder = `Describe the sound…  ${hotkeyLabel("focus-search")}`;
}

// F1 shortcuts modal: plain Modal wiring so it shares the backdrop/Esc close
// with the other dialogs and the controller's modal guard sees its visibility.
const shortcuts = new Modal("shortcuts-modal");
const shortcutsEl = shortcuts.el;
if (shortcutsEl) {
  const closeShortcuts = () => shortcuts.close();
  shortcuts.bind(closeShortcuts);
  shortcutsEl
    .querySelector<HTMLElement>(".modal-close")
    ?.addEventListener("click", closeShortcuts);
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
          shortcutsEl
            .querySelector<HTMLElement>(".modal-close")
            ?.focus();
        }
      },
      true,
    );
  }
}
