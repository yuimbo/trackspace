// ─── RightPanelBinder ───────────────────────────────────────
//
// Owns the right panel's tab strip. Selection stays pinned above it; the two
// tabs (`RIGHT_PANEL_TABS`) show and hide the sections tagged with
// `data-rp-panel`, and the choice is persisted on the model. The sections keep
// their ids, so the other coordinators are unaffected by the tab they sit in.

import { type Model, type RightPanelTab } from "../model";
import { PanelTabsBinder } from "./panel-tabs";

export interface RightPanelDeps {
  model: Model;
}

export class RightPanelBinder {
  private tabs: PanelTabsBinder;

  constructor(private deps: RightPanelDeps) {
    this.tabs = new PanelTabsBinder({
      tabsId: "rp-tabs",
      tabAttr: "data-rp-tab",
      panelAttr: "data-rp-panel",
      get: () => deps.model.rightPanelTab,
      set: (tab) => {
        deps.model.rightPanelTab = tab as RightPanelTab;
        deps.model.saveLS();
      },
    });
  }

  /** Wire the tab buttons; call once from the controller. */
  bind(): void {
    this.tabs.bind();
  }

  /** Activate one tab and persist it on the model. */
  setTab(tab: RightPanelTab): void {
    this.tabs.setTab(tab);
  }

  /** Mirror `model.rightPanelTab` onto the buttons and the tagged sections. */
  sync(): void {
    this.tabs.sync();
  }
}
