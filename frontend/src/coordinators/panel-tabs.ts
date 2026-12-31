// ─── PanelTabsBinder ────────────────────────────────────────
//
// Shared tab-strip behaviour: click + arrow/Home/End navigation, roving
// tabindex, active state, and hiding panels tagged with `panelAttr` that do not
// match the active tab. The owning panel supplies persistence via get/set.

export interface PanelTabsConfig {
  tabsId: string;
  tabAttr: string;
  panelAttr: string;
  get: () => string;
  set: (tab: string) => void;
}

export class PanelTabsBinder {
  constructor(private config: PanelTabsConfig) {}

  /** Wire the tab buttons; call once from the controller. */
  bind(): void {
    const $tabs = document.getElementById(this.config.tabsId);
    if ($tabs) {
      const tabs = [
        ...$tabs.querySelectorAll<HTMLElement>(`[${this.config.tabAttr}]`),
      ];
      for (const btn of tabs) {
        btn.addEventListener("click", () => {
          const tab = btn.getAttribute(this.config.tabAttr);
          if (tab) this.setTab(tab);
        });
      }
      $tabs.addEventListener("keydown", (e) => {
        const target = (e.target as HTMLElement | null)?.closest<HTMLElement>(
          `[${this.config.tabAttr}]`,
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
        const tab = nextTab.getAttribute(this.config.tabAttr);
        if (tab) this.setTab(tab);
        nextTab.focus();
      });
    }
    this.sync();
  }

  /** Activate one tab and persist it through the owning panel. */
  setTab(tab: string): void {
    this.config.set(tab);
    this.sync();
  }

  /** Mirror the active tab onto the buttons and tagged panels. */
  sync(): void {
    const active = this.config.get();
    const $tabs = document.getElementById(this.config.tabsId);
    if ($tabs) {
      for (const btn of $tabs.querySelectorAll<HTMLElement>(
        `[${this.config.tabAttr}]`,
      )) {
        const on = btn.getAttribute(this.config.tabAttr) === active;
        btn.classList.toggle("active", on);
        btn.setAttribute("aria-selected", on ? "true" : "false");
        btn.tabIndex = on ? 0 : -1;
      }
    }
    for (const el of document.querySelectorAll<HTMLElement>(
      `[${this.config.panelAttr}]`,
    )) {
      el.hidden = el.getAttribute(this.config.panelAttr) !== active;
    }
  }
}
