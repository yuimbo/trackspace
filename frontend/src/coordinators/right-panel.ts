// ─── RightPanelBinder ───────────────────────────────────────
//
// Owns the right panel's tab strip. Selection stays pinned above it; the two
// tabs (`RIGHT_PANEL_TABS`) show and hide the sections tagged with
// `data-rp-panel`, and the choice is persisted on the model. The sections keep
// their ids, so the other coordinators are unaffected by the tab they sit in.

import { type Model, type RightPanelTab } from "../model";

export interface RightPanelDeps {
  model: Model;
}

export class RightPanelBinder {
  constructor(private deps: RightPanelDeps) {}

  /** Wire the tab buttons; call once from the controller. */
  bind(): void {
    const $tabs = document.getElementById("rp-tabs");
    if ($tabs) {
      const tabs = [
        ...$tabs.querySelectorAll<HTMLElement>("[data-rp-tab]"),
      ];
      for (const btn of tabs) {
        btn.addEventListener("click", () => {
          const tab = btn.dataset.rpTab;
          if (tab) this.setTab(tab as RightPanelTab);
        });
      }
      $tabs.addEventListener("keydown", (e) => {
        const target = (e.target as HTMLElement | null)?.closest<HTMLElement>(
          "[data-rp-tab]",
        );
        if (!target || !tabs.includes(target)) return;
        const current = tabs.indexOf(target);
        let next = current;
        switch (e.key) {
          case "ArrowRight":
            next = (current + 1) % tabs.length;
            break;
          case "ArrowLeft":
            next = (current - 1 + tabs.length) % tabs.length;
            break;
          case "Home":
            next = 0;
            break;
          case "End":
            next = tabs.length - 1;
            break;
          default:
            return;
        }
        e.preventDefault();
        const nextTab = tabs[next];
        const tab = nextTab.dataset.rpTab;
        if (tab) this.setTab(tab as RightPanelTab);
        nextTab.focus();
      });
    }
    this.sync();
  }

  /** Activate one tab and persist it on the model. */
  setTab(tab: RightPanelTab): void {
    this.deps.model.rightPanelTab = tab;
    this.deps.model.saveLS();
    this.sync();
  }

  /** Mirror `model.rightPanelTab` onto the buttons and the tagged sections. */
  sync(): void {
    const active = this.deps.model.rightPanelTab;
    const $tabs = document.getElementById("rp-tabs");
    if ($tabs) {
      for (const btn of $tabs.querySelectorAll<HTMLElement>("[data-rp-tab]")) {
        const on = btn.dataset.rpTab === active;
        btn.classList.toggle("active", on);
        btn.setAttribute("aria-selected", on ? "true" : "false");
        btn.tabIndex = on ? 0 : -1;
      }
    }
    for (const el of document.querySelectorAll<HTMLElement>("[data-rp-panel]")) {
      el.hidden = el.dataset.rpPanel !== active;
    }
  }
}
