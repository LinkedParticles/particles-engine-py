/*
 * The notices of a graph render as one line.
 *
 * The engine classifies each disclosure sentence: what the render shows
 * (scope), something a cap, a floor or an exclusion left out (limit), or an
 * explanation that omits nothing (note), and whether it applies to the
 * picture or to a list in a panel. This module draws them by three rules:
 * scope is the header's to state; the limits on the picture and the notes
 * take one muted line, in their short forms; a cap on a panel's list is
 * stated in the panel. Which notices take the line, and in what order, is
 * the pure `noticeLine` in graphMarks.ts.
 */
import { GraphData } from "./api";
import { NoticeLike, noticeLine, noticesThatFit } from "./graphMarks";

/** Space between two entries of the line, in px. Matches `.notice-item`. */
const ITEM_GAP = 14;

/**
 * The line beneath a render's header, or null when the render carries no
 * limit on the view and no note. Selecting it lists every notice in full.
 */
export function noticeBar(data: GraphData): HTMLElement | null {
  // An engine that sends no `notices` sends every line in `disclosures`:
  // show each one in full, as a limit on the view.
  const notices: NoticeLike[] =
    data.notices ?? (data.disclosures ?? []).map((text) => ({ text }));
  const { line, full } = noticeLine(notices);
  if (line.length === 0) return null;

  const bar = el("div", "notice-line");
  const toggle = document.createElement("button");
  toggle.type = "button";
  toggle.className = "notice-toggle";
  toggle.setAttribute("aria-expanded", "false");
  toggle.title = "List every notice of this render in full";
  const items = line.map((n) => {
    const item = el("span", `notice-item notice-${n.kind}`, n.short);
    toggle.appendChild(item);
    return item;
  });
  const more = el("span", "notice-more");
  toggle.appendChild(more);
  bar.appendChild(toggle);

  const list = document.createElement("ul");
  list.className = "notice-full";
  list.hidden = true;
  for (const n of full) {
    const li = document.createElement("li");
    li.textContent = n.where === "panel" ? `${n.text} (stated in the panel it applies to)` : n.text;
    list.appendChild(li);
  }
  bar.appendChild(list);
  toggle.addEventListener("click", () => {
    list.hidden = !list.hidden;
    toggle.setAttribute("aria-expanded", String(!list.hidden));
  });

  // Entries that do not fit the width fold into "and N more". The first
  // never folds: it is the node cut when the render has one.
  const fit = (): void => {
    for (const item of items) item.hidden = false;
    more.textContent = "";
    const room = toggle.clientWidth;
    if (!room) return;
    more.textContent = `and ${items.length} more`;
    const moreWidth = more.offsetWidth;
    more.textContent = "";
    const kept = noticesThatFit(
      items.map((item) => item.offsetWidth),
      ITEM_GAP,
      room,
      moreWidth,
    );
    items.forEach((item, i) => {
      item.hidden = i >= kept;
    });
    if (kept < items.length) more.textContent = `and ${items.length - kept} more`;
  };
  if (typeof ResizeObserver !== "undefined") {
    // A re-render removes the bar, which resizes it to nothing: stop watching
    // then, so a long session does not collect observers on detached lines.
    const observer = new ResizeObserver(() => {
      if (bar.isConnected) fit();
      else observer.disconnect();
    });
    observer.observe(bar);
  }
  if (typeof requestAnimationFrame !== "undefined") requestAnimationFrame(fit);
  return bar;
}

/** What a capped list says in its own panel (rule 3). */
export function shownOf(shown: number, total: number, what: string): string {
  return `${shown.toLocaleString("en")} of ${total.toLocaleString("en")} ${what} shown`;
}

/**
 * What a render's header says its scope is, by name (rule 1). A
 * subject scope names its anchor by label, never by id; the other scopes keep
 * the engine's own words, which name no subject.
 */
export function scopeText(data: GraphData, hops: number): string {
  if (data.scope_type !== "subject") return data.census.scope;
  const anchor = data.nodes.find((n) => n.subject_id === data.scope_ref);
  const name = anchor?.label ?? data.scope_ref;
  return `${name} neighbourhood (${hops} hop${hops === 1 ? "" : "s"})`;
}

function el(tag: string, cls?: string, text?: string): HTMLElement {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
