// ─── LeftPanelBinder ────────────────────────────────────────
//
// Owns the left sidebar's tab strip: Search, Folder, Clusters.
// Panels are tagged with `data-sidebar-panel`; the choice persists on the model.

import { type Model, type SidebarTab } from "../model";
import { PanelTabsBinder } from "./panel-tabs";

export interface LeftPanelDeps {
  model: Model;
}

export class LeftPanelBinder {
  private tabs: PanelTabsBinder;

  constructor(private deps: LeftPanelDeps) {
    this.tabs = new PanelTabsBinder({
      tabsId: "sidebar-tabs",
      tabAttr: "data-sidebar-tab",
      panelAttr: "data-sidebar-panel",
      get: () => deps.model.sidebarTab,
      set: (tab) => {
        deps.model.sidebarTab = tab as SidebarTab;
        deps.model.saveLS();
      },
    });
  }

  /** Wire the tab buttons; call once from the controller. */
  bind(): void {
    this.tabs.bind();
  }

  /** Activate one tab and persist it on the model. */
  setTab(tab: SidebarTab): void {
    this.tabs.setTab(tab);
  }

  /** Mirror `model.sidebarTab` onto the buttons and the tagged sections. */
  sync(): void {
    this.tabs.sync();
  }
}
