/*
 * The subjects linked only to the anchor, as a list.
 *
 * The part an overview counts in no group holds the subjects that share
 * particles with the anchor and with no other neighbour. No line joins any
 * two of them, so a picture of them is a list drawn in a circle, and the node
 * cap cuts it where a list need not be cut. This module lists every member
 * the engine names: its label, its class when it has one, and the particles
 * it shares with the anchor.
 *
 * A part of the same kind that holds subjects past the read limit is not
 * listed: lines can join those, so the route draws it (graphView.ts).
 *
 * Nothing here computes a confidence, a rank or a group. A row opens the
 * particles the render carries for that subject (the ones inside the node
 * cut), and for a subject past the cut gives the count and the way to anchor
 * on it, where those particles are the anchor's own and none is capped.
 */
import { GraphData, GraphParams } from "./api";
import { noticeBar } from "./graphNotices";
import { buildScrubber, hashParams } from "./graphRender";
import { navigate } from "./router";
import { statusText } from "./status";

type Member = NonNullable<NonNullable<GraphData["groups"]>[number]["members"]>[number];

/** `""` is the subjects with no class; `null` is no filter. */
type KindFilter = string | null;

export function renderMemberList(view: HTMLElement, p: GraphParams, data: GraphData): void {
  const group = (data.groups ?? [])[0];
  const anchorId = data.scope_ref;
  const anchorName = data.nodes.find((n) => n.subject_id === anchorId)?.label ?? anchorId;
  const P = data.particles ?? {};
  // Sorted by the particles shared with the anchor, then by name.
  const members: Member[] = [...(group?.members ?? [])].sort(
    (a, b) => (b.link_weight ?? 0) - (a.link_weight ?? 0) || a.label.localeCompare(b.label),
  );
  const loaded = new Set(data.nodes.map((n) => n.subject_id));
  const total = group?.member_count ?? members.length;

  // --- header ----------------------------------------------------------------
  const head = el("div", "graph-head");
  head.appendChild(
    el(
      "div",
      "graph-meta",
      members.length < total
        ? `${members.length} of ${total} subjects listed, most particles shared first`
        : `${total} subject${total === 1 ? "" : "s"} listed, most particles shared first`,
    ),
  );
  view.appendChild(head);

  // The as-of scrubber, as on every Browse render. A tick
  // moves the list to that day.
  const scrubber = buildScrubber(data, p, (day) =>
    navigate("browse", hashParams({ ...p, as_of: day })),
  );
  if (scrubber) view.appendChild(scrubber);

  const notices = noticeBar(data);
  if (notices) view.appendChild(notices);

  // --- kinds: each member's effective class, the stored class or
  // else its Wikidata class; a chip matches a member whose stored class or
  // Wikidata class is its value, so it counts the members it shows.
  const totals: Record<string, number> = {};
  let unclassed = 0;
  for (const m of members) {
    const values = new Set([m.subject_class, m.wikidata_class].filter((v): v is string => !!v));
    for (const v of values) totals[v] = (totals[v] ?? 0) + 1;
    if (!m.subject_class) unclassed += 1;
  }
  const kinds = Object.keys(totals).sort();
  let filter: KindFilter = null;
  const chips: Array<[KindFilter, HTMLButtonElement]> = [];
  if (kinds.length) {
    const row = el("div", "kind-filter");
    row.appendChild(el("span", "kind-label", "kind"));
    const add = (kind: KindFilter, text: string): void => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "kind-chip";
      b.textContent = text;
      b.addEventListener("click", () => {
        filter = kind;
        draw();
      });
      chips.push([kind, b]);
      row.appendChild(b);
    };
    add(null, "all");
    for (const kind of kinds) add(kind, `${kind} ${totals[kind]}`);
    if (unclassed) add("", `none ${unclassed}`);
    view.appendChild(row);
  }

  // --- list + panel --------------------------------------------------------------
  const wrap = el("div", "graph-wrap");
  const list = el("div", "cy member-list");
  // A labelled group of buttons: each row keeps its button role, so a screen
  // reader announces it as something to press.
  list.setAttribute("role", "group");
  list.setAttribute("aria-label", `Subjects linked only to ${anchorName}`);
  const panel = el("aside", "gpanel");
  wrap.append(list, panel);
  view.appendChild(wrap);
  view.appendChild(
    el(
      "div",
      "graph-legend",
      `Each subject here shares particles with ${anchorName} and with no other neighbour, ` +
        "so no line joins any two of them. A row lists the particles this render loaded for " +
        "its subject. For the rest, anchor on the subject.",
    ),
  );

  let picked: HTMLElement | null = null;

  const showMember = (m: Member, row: HTMLElement): void => {
    if (picked) picked.classList.remove("on");
    picked = row;
    row.classList.add("on");
    panel.className = "gpanel open";
    panel.replaceChildren(el("h2", "", m.label));
    const idRow = el("div", "sub");
    idRow.appendChild(el("code", "", m.subject_id));
    idRow.appendChild(document.createTextNode(" "));
    const anchorHere = el("a", "copyid", "anchor here");
    anchorHere.addEventListener("click", () =>
      navigate("browse", {
        scope: "subject",
        subject_id: m.subject_id,
        ...(p.as_of ? { as_of: p.as_of } : {}),
        ...(p.history ? { history: "true" } : {}),
      }),
    );
    idRow.appendChild(anchorHere);
    panel.appendChild(idRow);
    const weight = m.link_weight ?? 0;
    panel.appendChild(
      el(
        "div",
        "sub",
        (m.subject_class ? `${m.subject_class} · ` : "") +
          `${weight} particle${weight === 1 ? "" : "s"} shared with ${anchorName}`,
      ),
    );
    if (!loaded.has(m.subject_id)) {
      panel.appendChild(
        el(
          "div",
          "sub",
          "This render did not load its particles: it is past the node cap. Anchor on it " +
            `to read them, where they are ${m.label}'s own and none is capped.`,
        ),
      );
      return;
    }
    const shared = Object.keys(P).filter((pid) => {
      const ids = P[pid].subject_ids ?? [];
      return ids.indexOf(m.subject_id) !== -1 && ids.indexOf(anchorId) !== -1;
    });
    shared.sort((a, b) => (P[b].effective_confidence ?? 0) - (P[a].effective_confidence ?? 0));
    for (const pid of shared) panel.appendChild(particleRow(P[pid]));
    if (!shared.length) panel.appendChild(el("div", "sub", "no particles on this lens"));
  };

  function draw(): void {
    for (const [kind, chip] of chips) chip.classList.toggle("on", kind === filter);
    list.replaceChildren();
    const head_ = el("div", "member-row member-head");
    head_.append(
      el("span", "member-name", "subject"),
      el("span", "member-kind", "kind"),
      el("span", "member-count", `particles shared with ${anchorName}`),
    );
    list.appendChild(head_);
    for (const m of members) {
      const kind = m.subject_class ?? "";
      if (filter !== null && kind !== filter && (filter === "" || m.wikidata_class !== filter)) {
        continue;
      }
      const row = document.createElement("button");
      row.type = "button";
      row.className = "member-row";
      row.append(
        el("span", "member-name", m.label),
        el("span", "member-kind", kind),
        el("span", "member-count", String(m.link_weight ?? 0)),
      );
      row.addEventListener("click", () => showMember(m, row));
      list.appendChild(row);
    }
  }
  draw();
}

/** One claim, as the overview's anchor panel shows one: the payload's own values. */
function particleRow(info: NonNullable<GraphData["particles"]>[string]): HTMLElement {
  const r = el("div", `prow${info.ghost ? " ghost" : ""}`);
  const top = el("div");
  top.appendChild(el("span", `chip ${info.status}`, statusText(info.status, info.status_reason)));
  if (info.contested) top.appendChild(el("span", "chip contested", "contested"));
  r.appendChild(top);
  r.appendChild(el("div", "content", info.content));
  const bar = el("div", "bar");
  const fill = document.createElement("i");
  fill.style.width = `${Math.round((info.effective_confidence ?? 0) * 100)}%`;
  bar.appendChild(fill);
  r.appendChild(bar);
  r.appendChild(
    el(
      "div",
      "kv",
      `confidence ${info.confidence.toFixed(2)} → effective ` +
        `${(info.effective_confidence ?? 0).toFixed(2)}`,
    ),
  );
  return r;
}

function el(tag: string, cls?: string, text?: string): HTMLElement {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
