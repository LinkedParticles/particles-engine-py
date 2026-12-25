/*
 * The neighbourhood overview: one subject's whole neighbourhood as
 * counted, captioned parts, with the anchor the only subject drawn.
 *
 * The engine does the work. It groups every neighbour by the particles they
 * share, divides them into parts (the largest groups, the smaller groups
 * together, the subjects in no group) and captions each group by its
 * most-linked subjects. This module only draws that: where each mark sits is
 * the pure `overviewLayout` in graphMarks.ts, and nothing here computes a
 * confidence, a rank or a group.
 *
 * A part's area is how many subjects it holds, its line to the anchor how
 * many particles it shares with it, its shade the best-supported of those,
 * and the band round it the share of each kind among its subjects. Opening a
 * part asks the engine for the subject render of that part, addressed by a
 * member subject. A line between two parts is a count and lists no particle.
 *
 * The same module draws the overview of one part: the part's
 * own groups, placed by the same function, with no anchor drawn and the lines
 * between the groups always shown, since they are the structure that picture
 * has. The engine says which it is, by naming the part in `enclosing`.
 */
import { GraphData, GraphGroup, GraphParams, Particle } from "./api";
import {
  OverviewLayout,
  overviewLabelLines,
  overviewLayout,
  overviewLineWidth,
  wrapCaption,
} from "./graphMarks";
import { noticeBar, scopeText, shownOf } from "./graphNotices";
import { hashParams, nodeShade } from "./graphRender";
import { navigate } from "./router";

const SVG_NS = "http://www.w3.org/2000/svg";
const CAPTION_FONT = 11;
/** An average glyph is about this share of the font size wide. */
const GLYPH = 0.56;
/** The most lines a caption takes; fewer where a part's band is short. */
const CAPTION_LINES = 3;
/** How many kinds get a colour of their own in the band; the rest share one. */
const KIND_COLOURS = 4;

/** `""` is the subjects with no class; `null` is no filter. */
type KindFilter = string | null;

/**
 * Fetches the claims a written title was composed from, by particle id. It
 * returns the ones it could load, in order; the panel says how many it could
 * not.
 */
export type ClaimLoader = (ids: string[]) => Promise<Particle[]>;

export function renderOverview(
  view: HTMLElement,
  p: GraphParams,
  data: GraphData,
  loadClaims?: ClaimLoader,
): void {
  const groups: GraphGroup[] = data.groups ?? [];
  const links = data.group_links ?? [];
  const anchor = data.nodes[0];
  const anchorLabel = anchor?.label ?? data.scope_ref;
  const neighbours = data.census.grouped_subjects ?? 0;
  // The overview of one part of the neighbourhood: drawn
  // without the anchor, which the bar above the picture names.
  const inner = data.enclosing != null;
  const counted = inner ? "subject" : "neighbour";
  // A part that is a group is called a group. "Part" is the word for the two
  // other kinds and for a count that mixes kinds (ruling 11).
  const partWord = (g: GraphGroup): string => (g.kind === "group" ? "group" : "part");
  const partsWord = groups.every((g) => g.kind === "group") ? "group" : "part";
  const partsCounted = `${groups.length} ${partsWord}${groups.length === 1 ? "" : "s"}`;

  // --- header ----------------------------------------------------------------
  const head = el("div", "graph-head");
  const meta = [
    `${neighbours} ${counted}${neighbours === 1 ? "" : "s"} in ${partsCounted}`,
    // Scope by name, once.
    inner ? `one group of the ${scopeText(data, p.hops ?? 1)}` : scopeText(data, p.hops ?? 1),
  ];
  if (data.as_of) meta.push(`as of ${String(data.as_of).slice(0, 10)}`);
  head.appendChild(el("div", "graph-meta", meta.join(" · ")));
  view.appendChild(head);

  // Notices: one line, and only when something is left out.
  const notices = noticeBar(data);
  if (notices) view.appendChild(notices);

  // --- kinds: read from the stored class, never named here ------
  const kindTotals: Record<string, number> = {};
  let unclassed = 0;
  for (const g of groups) {
    unclassed += g.unclassed ?? 0;
    for (const [kind, count] of Object.entries(g.classes ?? {})) {
      kindTotals[kind] = (kindTotals[kind] ?? 0) + count;
    }
  }
  const kinds = Object.keys(kindTotals).sort();
  const kindClass = (kind: string): string =>
    `ov-k${Math.min(KIND_COLOURS, Math.max(0, kinds.indexOf(kind)))}`;
  let filter: KindFilter = null;
  const countOf = (g: GraphGroup, kind: KindFilter): number =>
    kind === null ? g.member_count : kind === "" ? (g.unclassed ?? 0) : (g.classes?.[kind] ?? 0);

  const filterRow = el("div", "kind-filter");
  const chips: Array<[KindFilter, HTMLButtonElement]> = [];
  const addChip = (kind: KindFilter, text: string, swatch?: string): void => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "kind-chip";
    if (swatch) {
      const dot = el("i", `kind-dot ${swatch}`);
      b.appendChild(dot);
    }
    b.appendChild(document.createTextNode(text));
    b.addEventListener("click", () => {
      filter = kind;
      draw();
    });
    chips.push([kind, b]);
    filterRow.appendChild(b);
  };
  if (kinds.length) {
    filterRow.appendChild(el("span", "kind-label", "kind"));
    addChip(null, "all");
    for (const kind of kinds) addChip(kind, `${kind} ${kindTotals[kind]}`, kindClass(kind));
    if (unclassed) addChip("", `none ${unclassed}`, "ov-knone");
    view.appendChild(filterRow);
  }

  // --- stage + panel -----------------------------------------------------------
  const wrap = el("div", "graph-wrap");
  const stage = el("div", "cy overview");
  const panel = el("aside", "gpanel");
  wrap.append(stage, panel);
  view.appendChild(wrap);
  view.appendChild(
    legend(
      kinds.length > 0,
      groups.some((g) => g.title),
      inner,
    ),
  );

  let selected: number | null = null;
  let hovered: number | null = null;

  // A part of a part is addressed by a subject it holds and a depth.
  const openPart = (g: GraphGroup): void =>
    navigate(
      "browse",
      hashParams({
        ...p,
        view: undefined,
        part: g.part,
        part_kind: g.kind,
        depth: inner ? 2 : undefined,
      }),
    );
  const reanchor = (subjectId: string): void =>
    navigate("browse", {
      scope: "subject",
      subject_id: subjectId,
      ...(p.as_of ? { as_of: p.as_of } : {}),
      ...(p.history ? { history: "true" } : {}),
    });

  // --- the detail panel --------------------------------------------------------
  const kindWord: Record<string, string> = {
    group: "a group of subjects that share particles",
    smaller_groups: "the smaller groups, counted together",
    ungrouped: inner
      ? "subjects in no group of this part"
      : "subjects that share particles with no other neighbour",
  };

  const showPart = (i: number): void => {
    const g = groups[i];
    panel.className = "gpanel open";
    if (g.title) {
      // A written title is the part's name, set apart from every
      // label that names a subject, with the caption beneath it.
      panel.replaceChildren(el("h2", "ov-title-head", g.title.text));
      panel.appendChild(el("div", "ov-caption-line", g.caption));
      panel.appendChild(titleNote(g.title, loadClaims));
    } else {
      panel.replaceChildren(el("h2", "", g.caption));
    }
    panel.appendChild(
      el(
        "div",
        "sub",
        `${kindWord[g.kind] ?? g.kind} · ${g.member_count} subject${g.member_count === 1 ? "" : "s"}` +
          (g.kind === "smaller_groups" ? ` in ${g.group_count} groups` : "") +
          ` · ${g.particle_count} particle${g.particle_count === 1 ? "" : "s"} shared with ` +
          `${anchorLabel} · best-supported claim ${(g.max_effective_confidence ?? 0).toFixed(2)}`,
      ),
    );
    if (g.member_links) {
      // The lines a picture of the part draws.
      const lines = g.member_links;
      panel.appendChild(
        el(
          "div",
          "sub",
          `${lines} line${lines === 1 ? "" : "s"} among its subjects` +
            (g.cross_group_links ? `, ${g.cross_group_links} between groups inside it` : ""),
        ),
      );
    }
    const row = el("div", "btn-row");
    const open = document.createElement("button");
    open.type = "button";
    open.className = "btn primary";
    open.textContent = `Open this ${partWord(g)}`;
    open.addEventListener("click", () => openPart(g));
    row.appendChild(open);
    panel.appendChild(row);

    const classBits = Object.entries(g.classes ?? {}).map(([k, n]) => `${k} ${n}`);
    if (g.unclassed) classBits.push(`none ${g.unclassed}`);
    if (classBits.length) panel.appendChild(el("div", "sub", `kinds: ${classBits.join(" · ")}`));
    // how many of the Wikidata classes rest on a scored link
    // rather than an asserted one.
    if (g.wikidata_scored) {
      panel.appendChild(
        el("div", "sub", `${g.wikidata_scored} Wikidata class(es) from a scored link`),
      );
    }

    for (const m of g.members ?? []) {
      const r = el("div", "prow");
      const a = el("a", "", m.label);
      a.title = "Anchor the render on this subject";
      a.addEventListener("click", () => reanchor(m.subject_id));
      r.appendChild(a);
      r.appendChild(
        el(
          "div",
          "kv",
          `${m.link_weight ?? 0} particle${(m.link_weight ?? 0) === 1 ? "" : "s"} shared with ` +
            `${anchorLabel}` +
            (m.subject_class ? ` · ${m.subject_class}` : ""),
        ),
      );
      panel.appendChild(r);
    }
    const listed = (g.members ?? []).length;
    if (g.member_count > listed) {
      panel.appendChild(
        el(
          "div",
          "sub",
          `The ${listed} most-linked of ${g.member_count}. Open the ${partWord(g)} to see the rest.`,
        ),
      );
    }

    const crossing = links.filter((l) => l.source === g.part || l.target === g.part);
    if (crossing.length) {
      panel.appendChild(el("div", "sub", "particles shared with other parts:"));
      for (const l of crossing.sort((a, b) => b.particle_count - a.particle_count)) {
        const other = groups.find((x) => x.part === (l.source === g.part ? l.target : l.source));
        panel.appendChild(el("div", "kv", `${l.particle_count} · ${other?.caption ?? "a part"}`));
      }
      panel.appendChild(
        el(
          "div",
          "sub",
          "These are counts. A line between two parts lists no particle: anchor on a " +
            "member to read the ones that cross.",
        ),
      );
    }
  };

  const showLink = (a: GraphGroup, b: GraphGroup, count: number): void => {
    panel.className = "gpanel open";
    panel.replaceChildren(el("h2", "", `${a.caption} ↔ ${b.caption}`));
    panel.appendChild(
      el(
        "div",
        "sub",
        `${count} particle${count === 1 ? "" : "s"} name a subject of each part. This line is ` +
          "a count and lists no particle. Open either part for the links inside it, or " +
          "anchor on a member to read the ones that cross.",
      ),
    );
  };

  const showAnchor = (): void => {
    panel.className = "gpanel open";
    panel.replaceChildren(el("h2", "", anchorLabel));
    const idRow = el("div", "sub");
    idRow.appendChild(el("code", "", data.scope_ref));
    panel.appendChild(idRow);
    panel.appendChild(
      el(
        "div",
        "sub",
        (anchor?.subject_class ? `${anchor.subject_class} · ` : "") +
          `${neighbours} neighbour${neighbours === 1 ? "" : "s"} counted in ${partsCounted}`,
      ),
    );
    const cargo = anchor?.cargo ?? [];
    if (cargo.length) panel.appendChild(el("div", "sub", "claims that name no neighbour:"));
    for (const pid of cargo) {
      const info = data.particles?.[pid];
      if (!info) continue;
      const r = el("div", `prow${info.ghost ? " ghost" : ""}`);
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
          `effective confidence ${(info.effective_confidence ?? 0).toFixed(2)}` +
            (info.contested ? " · ⚠ contested" : ""),
        ),
      );
      panel.appendChild(r);
    }
    if ((anchor?.cargo_truncated ?? 0) > 0) {
      // A cap on a list is stated in the list.
      panel.appendChild(
        el(
          "div",
          "sub",
          `${shownOf(cargo.length, cargo.length + (anchor?.cargo_truncated ?? 0), "claims")} ` +
            "(graph.max_particles_per_subject)",
        ),
      );
    }
  };

  // Selecting never rebuilds a mark, so the mark keeps the keyboard focus.
  const markPicked = (): void => {
    svg.querySelectorAll(".ov-part").forEach((node, k) => {
      node.classList.toggle("ov-picked", k === selected);
    });
    drawCross();
  };

  const closePanel = (): void => {
    selected = null;
    panel.className = "gpanel";
    markPicked();
  };

  // --- drawing -----------------------------------------------------------------
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", "ov-svg");
  svg.setAttribute("role", "group");
  svg.setAttribute(
    "aria-label",
    inner
      ? `Overview of one group of ${anchorLabel}'s neighbourhood: ${neighbours} subjects in ` +
          partsCounted
      : `Overview of ${anchorLabel}: ${neighbours} neighbours in ${partsCounted}`,
  );
  stage.appendChild(svg);

  const shape = (name: string, attrs: Record<string, string | number>): SVGElement => {
    const node = document.createElementNS(SVG_NS, name);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    return node;
  };

  let layout: OverviewLayout = overviewLayout([], 900, 444);
  let crossLayer: SVGElement = shape("g", {});

  // Links between parts: for the part under the pointer, else the selected
  // one. Only this layer changes on hover, so a mark is never rebuilt under
  // the pointer. In the overview of one part there is no anchor and no line
  // to it, so every link between two parts is drawn, and the ones of the part
  // in focus stand out.
  function drawCross(): void {
    crossLayer.replaceChildren();
    const focus = hovered ?? selected;
    if (focus === null && !inner) return;
    for (const l of links) {
      const i = groups.findIndex((x) => x.part === l.source);
      const j = groups.findIndex((x) => x.part === l.target);
      if (i < 0 || j < 0) continue;
      const touches = focus !== null && (i === focus || j === focus);
      if (!inner && !touches) continue;
      const a = layout.parts[i];
      const b = layout.parts[j];
      // A wider transparent line takes the click on a thin one.
      let grab: SVGElement;
      if (inner) {
        // Two marks on one side sit nearly above each other, so straight
        // lines among them would lie on top of one another. Each line bows
        // towards the middle, which nothing occupies, and the further apart
        // its ends the deeper it goes.
        const d = betweenPath(a, b);
        crossLayer.appendChild(
          shape("path", {
            d,
            "stroke-width": overviewLineWidth(l.particle_count),
            class: `ov-cross ov-between${touches ? " ov-between-on" : ""}`,
          }),
        );
        grab = shape("path", { d, "stroke-width": 14, class: "ov-cross-hit" });
      } else {
        const at = { x1: a.x, y1: a.y, x2: b.x, y2: b.y };
        crossLayer.appendChild(
          shape("line", {
            ...at,
            "stroke-width": overviewLineWidth(l.particle_count),
            class: "ov-cross",
          }),
        );
        grab = shape("line", { ...at, "stroke-width": 14, class: "ov-cross-hit" });
      }
      grab.addEventListener("click", () => {
        if (!inner) selected = focus;
        showLink(groups[i], groups[j], l.particle_count);
      });
      crossLayer.appendChild(grab);
    }
  }

  function draw(): void {
    const width = stage.clientWidth || 900;
    const height = stage.clientHeight || 444;
    layout = overviewLayout(
      groups.map((g) => g.member_count),
      width,
      height,
    );
    svg.setAttribute("viewBox", `${-width / 2} ${-height / 2} ${width} ${height}`);
    // A redraw rebuilds every mark: remember which one had the keyboard focus.
    const active = document.activeElement;
    const focusedPart = Array.from(svg.querySelectorAll(".ov-part")).indexOf(active as Element);
    const focusedAnchor = active !== null && active === svg.querySelector(".ov-anchor");
    svg.replaceChildren();
    for (const [kind, chip] of chips) chip.classList.toggle("on", kind === filter);

    const hit = shape("rect", {
      x: -width / 2,
      y: -height / 2,
      width,
      height,
      class: "ov-ground",
    });
    hit.addEventListener("click", closePanel);
    svg.appendChild(hit);

    // Lines first, so every mark sits on top of them.
    const lines = shape("g", { class: "ov-lines" });
    svg.appendChild(lines);
    groups.forEach((g, i) => {
      // The overview of one part draws no anchor, so no line to it.
      if (inner) return;
      const m = layout.parts[i];
      const dim = filter !== null && countOf(g, filter) === 0;
      lines.appendChild(
        shape("line", {
          x1: 0,
          y1: 0,
          x2: m.x,
          y2: m.y,
          "stroke-width": overviewLineWidth(g.particle_count ?? 0),
          class: `ov-line${dim ? " ov-dim" : ""}`,
        }),
      );
    });

    crossLayer = shape("g", { class: "ov-cross-layer" });
    svg.appendChild(crossLayer);
    drawCross();

    const maxChars = layout.captionWidth / (CAPTION_FONT * GLYPH);
    const lineHeight = CAPTION_FONT * 1.2;
    // A caption and its count line fit the band the part has to itself.
    const captionRoom = Math.max(
      1,
      Math.min(CAPTION_LINES, Math.floor(layout.band / lineHeight) - 1),
    );
    groups.forEach((g, i) => {
      const m = layout.parts[i];
      const shown = countOf(g, filter);
      const dim = filter !== null && shown === 0;
      const part = shape("g", {
        class:
          `ov-part ov-${g.kind}` + (dim ? " ov-dim" : "") + (selected === i ? " ov-picked" : ""),
        transform: `translate(${m.x} ${m.y})`,
        tabindex: 0,
        role: "button",
        "aria-label":
          `${g.title ? `${g.title.text} (${g.caption})` : g.caption}: ${g.member_count} ` +
          `subjects, ${g.particle_count} particles shared with ${anchorLabel}`,
      });
      // The whole of a part answers the pointer: its mark, its caption and
      // the space between them.
      const reach = m.r + 9 + layout.captionWidth;
      const tall = Math.max(2 * m.r + 8, layout.band - 4);
      part.appendChild(
        shape("rect", {
          x: m.side === "right" ? -m.r - 4 : -reach,
          y: -tall / 2,
          width: reach + m.r + 4,
          height: tall,
          class: "ov-hit",
        }),
      );
      const circle = shape("circle", { r: m.r, class: "ov-mark" });
      (circle as SVGElement & { style: CSSStyleDeclaration }).style.fill = nodeShade(
        g.max_effective_confidence ?? 0,
      );
      part.appendChild(circle);

      // The band: the share of each kind among the part's subjects.
      if (kinds.length && g.member_count > 0) {
        const bandR = m.r + 3.5;
        let offset = 25; // start at the top
        const segment = (count: number, cls: string): void => {
          if (!count) return;
          const share = (100 * count) / g.member_count;
          part.appendChild(
            shape("circle", {
              r: bandR,
              class: `ov-band ${cls}`,
              pathLength: 100,
              "stroke-dasharray": `${share} ${100 - share}`,
              "stroke-dashoffset": offset,
            }),
          );
          offset -= share;
        };
        for (const kind of kinds) segment(g.classes?.[kind] ?? 0, kindClass(kind));
        segment(g.unclassed ?? 0, "ov-knone");
      }

      // The caption, on the side away from the anchor.
      const sign = m.side === "right" ? 1 : -1;
      const text = shape("text", {
        x: sign * (m.r + 9),
        y: 0,
        "text-anchor": m.side === "right" ? "start" : "end",
        class: "ov-caption",
        "font-size": CAPTION_FONT,
      });
      // The count has a line of its own, so the drawn caption drops the
      // engine's "and N more".
      const drawn = g.caption.replace(/\s+and \d+ more$/, "");
      const labelLines = overviewLabelLines(g.title?.text ?? null, drawn, maxChars, captionRoom);
      const countLine =
        filter === null
          ? `${g.member_count} subject${g.member_count === 1 ? "" : "s"}`
          : `${shown} of ${g.member_count} ${filter === "" ? "with no class" : filter}`;
      const all = [
        ...labelLines.map((line) => ({
          text: line.text,
          cls: line.kind === "title" ? "ov-title" : "",
        })),
        { text: countLine, cls: "ov-count" },
      ];
      const top = -((all.length - 1) * lineHeight) / 2;
      all.forEach((line, k) => {
        const span = shape("tspan", {
          x: sign * (m.r + 9),
          y: top + k * lineHeight,
          "dominant-baseline": "middle",
          class: line.cls,
        });
        span.textContent = line.text;
        text.appendChild(span);
      });
      part.appendChild(text);
      const tip = shape("title", {});
      tip.textContent = g.title ? `${g.title.text}\n${g.caption}` : g.caption;
      part.appendChild(tip);

      part.addEventListener("mouseenter", () => {
        hovered = i;
        drawCross();
      });
      part.addEventListener("mouseleave", () => {
        if (hovered === i) {
          hovered = null;
          drawCross();
        }
      });
      const pick = (): void => {
        selected = i;
        hovered = null;
        showPart(i);
        markPicked();
      };
      part.addEventListener("click", pick);
      part.addEventListener("dblclick", () => openPart(g));
      part.addEventListener("keydown", (ev) => {
        const key = (ev as KeyboardEvent).key;
        if (key === "Enter" || key === " ") {
          ev.preventDefault();
          if (selected === i) openPart(g);
          else pick();
        }
      });
      svg.appendChild(part);
    });

    // The anchor: the one subject an overview draws. The overview of one part
    // leaves it out, as an opened part does.
    if (inner) {
      const refocusPart = focusedPart >= 0 ? svg.querySelectorAll(".ov-part")[focusedPart] : null;
      if (refocusPart) (refocusPart as SVGElement).focus();
      return;
    }
    const centre = shape("g", { class: "ov-anchor", tabindex: 0, role: "button" });
    const dot = shape("circle", { r: layout.anchor.r, class: "ov-mark" });
    (dot as SVGElement & { style: CSSStyleDeclaration }).style.fill = nodeShade(
      anchor?.max_effective_confidence ?? 0,
    );
    centre.appendChild(dot);
    const name = shape("text", {
      x: 0,
      y: layout.anchor.r + 13,
      "text-anchor": "middle",
      class: "ov-caption ov-anchor-name",
      "font-size": CAPTION_FONT + 1,
    });
    name.textContent = wrapCaption(anchorLabel, 28, 1)[0] ?? "";
    centre.appendChild(name);
    const pickAnchor = (): void => {
      selected = null;
      showAnchor();
      markPicked();
    };
    centre.addEventListener("click", pickAnchor);
    centre.addEventListener("keydown", (ev) => {
      const key = (ev as KeyboardEvent).key;
      if (key === "Enter" || key === " ") {
        ev.preventDefault();
        pickAnchor();
      }
    });
    svg.appendChild(centre);

    const refocus = focusedAnchor
      ? centre
      : focusedPart >= 0
        ? svg.querySelectorAll(".ov-part")[focusedPart]
        : null;
    if (refocus) (refocus as SVGElement).focus();
  }

  draw();
  // The stage has no size until it is laid out, and changes size with the
  // window and the panel: place the marks again whenever it does.
  if (typeof ResizeObserver !== "undefined") {
    let last = `${stage.clientWidth}x${stage.clientHeight}`;
    new ResizeObserver(() => {
      const now = `${stage.clientWidth}x${stage.clientHeight}`;
      if (now !== last && stage.isConnected) {
        last = now;
        draw();
      }
    }).observe(stage);
  }
}

/**
 * The line between two parts of a part's overview: a curve from one mark to
 * the other whose control point is a quarter of the way out from the centre
 * to the midpoint of its ends. Pure.
 */
function betweenPath(a: { x: number; y: number }, b: { x: number; y: number }): string {
  const cx = ((a.x + b.x) / 2) * 0.25;
  const cy = ((a.y + b.y) / 2) * 0.25;
  const n = (v: number): number => Math.round(v * 10) / 10;
  return `M ${n(a.x)} ${n(a.y)} Q ${n(cx)} ${n(cy)} ${n(b.x)} ${n(b.y)}`;
}

/**
 * Who wrote a part's title, when and from what, with the claims one click
 * away. A title is text the engine composed and never a belief,
 * so the note says so, and the claims are the store's own particles.
 */
function titleNote(
  title: NonNullable<GraphGroup["title"]>,
  loadClaims: ClaimLoader | undefined,
): HTMLElement {
  const wrap = el("div", "ov-title-note");
  const when = new Date(title.written_at);
  const day = Number.isNaN(when.getTime()) ? title.written_at : when.toISOString().slice(0, 10);
  wrap.appendChild(
    el(
      "div",
      "sub",
      `Title written by ${title.written_by} on ${day}, from ${title.claims} ` +
        `claim${title.claims === 1 ? "" : "s"} about ${title.members} ` +
        `member${title.members === 1 ? "" : "s"}. It is a caption the engine composed, ` +
        "not a belief the store holds.",
    ),
  );
  const ids = title.basis_particle_ids ?? [];
  if (!loadClaims || ids.length === 0) return wrap;
  const row = el("div", "btn-row");
  const show = document.createElement("button");
  show.type = "button";
  show.className = "btn";
  show.textContent = "Show the claims it was written from";
  row.appendChild(show);
  wrap.appendChild(row);
  const list = el("div", "ov-title-claims");
  wrap.appendChild(list);
  show.addEventListener("click", () => {
    show.disabled = true;
    show.textContent = "Loading the claims…";
    loadClaims(ids).then(
      (claims) => {
        if (claims.length === 0) {
          show.disabled = false;
          show.textContent = "Show the claims it was written from";
          list.replaceChildren(el("div", "sub", "The claims could not be loaded. Try again."));
          return;
        }
        row.remove();
        list.replaceChildren();
        const missing = ids.length - claims.length;
        if (missing > 0) {
          list.appendChild(
            el("div", "sub", `${missing} of ${ids.length} claims could not be loaded.`),
          );
        }
        for (const c of claims) {
          const item = document.createElement("details");
          item.className = "prow";
          const head = document.createElement("summary");
          head.textContent = c.content;
          item.appendChild(head);
          const confidence = c.confidence?.value;
          item.appendChild(
            el(
              "div",
              "kv",
              `${c.status}` +
                (typeof confidence === "number" ? ` · confidence ${confidence.toFixed(2)}` : "") +
                ` · asserted ${String(c.asserted_at ?? "").slice(0, 10)} · ${c.id}`,
            ),
          );
          list.appendChild(item);
        }
      },
      () => {
        show.disabled = false;
        show.textContent = "Show the claims it was written from";
        list.replaceChildren(el("div", "sub", "The claims could not be loaded. Try again."));
      },
    );
  });
  return wrap;
}

function legend(withKinds: boolean, withTitles: boolean, inner: boolean): HTMLElement {
  const entries: Array<[string, string]> = inner
    ? [
        ["area", "how many subjects the group holds"],
        ["line", "two groups share particles; its width is how many. A count, with no particle"],
        ["shade", "best-supported claim the group shares with the anchor (display aggregate)"],
        ["dashed", "the smaller groups counted together, and the subjects in no group"],
        ["caption", "a group is named by its most-linked subjects; the store does not claim it"],
        ["not shown", "the anchor, named above; contested marks and utility show in a group"],
      ]
    : [
        ["area", "how many subjects the part holds"],
        ["line width", "particles the part shares with the anchor"],
        ["shade", "best-supported claim among those particles (display aggregate)"],
        [
          "dashed",
          "the smaller groups counted together, and the subjects linked to no other neighbour",
        ],
        ["caption", "a group is named by its most-linked subjects; the store does not claim it"],
        ["lines between parts", "shown for the part under the pointer; a count, with no particle"],
        ["not shown", "contested marks and utility show once a part is opened"],
      ];
  if (withKinds) entries.splice(3, 0, ["band", "share of each kind among the part's subjects"]);
  if (withTitles) {
    const at = entries.findIndex(([mark]) => mark === "caption");
    entries.splice(at, 0, [
      "title",
      "a title in italics was written by a model from the group's claims; " +
        "the line beneath names its most-linked subjects",
    ]);
  }
  const wrap = el("div", "graph-legend");
  for (const [mark, meaning] of entries) {
    const span = el("span");
    span.appendChild(el("b", "", mark));
    span.appendChild(document.createTextNode(` ${meaning}`));
    wrap.appendChild(span);
  }
  return wrap;
}

function el(tag: string, cls?: string, text?: string): HTMLElement {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
