/*
 * The pure Cytoscape mount for GraphData renders (encodings).
 *
 * Shared by the #/browse route (graphView.ts — full render with the as-of
 * scrubber) and the #/query page's inline "knowledge consulted" graph
 * (queryView.ts — same render, no scrubber). Everything epistemic arrives
 * server-computed: NO client-side confidence math, ever — a render here is
 * a projection of engine state.
 *
 * Deep links inside the render (anchor-here, show-history, tick jumps)
 * navigate the #/browse route: from the inline query context they
 * deliberately promote the reader into the full Browse view.
 */
import { GraphData, GraphParams, GraphParticleInfo } from "./api";
import {
  Box,
  EdgeBundle,
  LabelCandidate,
  LabelMetrics,
  LabelOption,
  LabelSide,
  RingNode,
  bundleEdges,
  bundleWidth,
  canvasFit,
  edgeKind,
  edgeLineStyle,
  labelBox,
  labelMetrics,
  labelPriority,
  outwardSide,
  pickLabels,
  placeLabelBoxes,
  ringPositions,
  sideOrder,
  wrappedSize,
} from "./graphMarks";
import { noticeBar, scopeText, shownOf } from "./graphNotices";
import { conflictCardKey } from "../../curation-core/src/index.ts";
import { navigate, routeHash } from "./router";
import { reasonNote, statusText } from "./status";
import { tokenPercent, tokenValue } from "./theme";

// ---------------------------------------------------------------------------
// Vendored-Cytoscape loader (same-origin <script>; loaded once, on demand)
// ---------------------------------------------------------------------------

export type CytoscapeCtor = (opts: Record<string, unknown>) => CyInstance;
type CyInstance = {
  layout(opts: Record<string, unknown>): { run(): void };
  viewport(view: { zoom: number; pan: { x: number; y: number } }): void;
  resize(): void;
  zoom(): number;
  pan(): { x: number; y: number };
  on(event: string, selectorOrCb: string | ((ev: CyEvent) => void), cb?: (ev: CyEvent) => void): void;
  nodes(): { forEach(cb: (n: CyEle) => void): void };
  edges(): { forEach(cb: (e: CyEle) => void): void };
  batch(cb: () => void): void;
  style(): {
    fromJson(sheet: ReadonlyArray<Record<string, unknown>>): { update(): void };
  };
  destroy(): void;
};
type CyEvent = { target: CyEle | CyInstance };
type CyEle = {
  id(): string;
  data(key?: string): string;
  position(): { x: number; y: number };
  renderedPosition(): { x: number; y: number };
  width(): number;
  height(): number;
  toggleClass(cls: string, state: boolean): void;
};

// Layout preference (presentation-only, so it lives in localStorage rather
// than the hash — deep links stay pure API transcriptions, PARITY.md §6).
// "rings" = the deterministic layouts; "force" = cose physics
// seeded from the deterministic layout (randomize:false), so the same store
// state still yields the same picture.
type LayoutMode = "rings" | "force";
const LAYOUT_KEY = "particles.graphLayout";

function loadLayoutMode(): LayoutMode {
  try {
    return localStorage.getItem(LAYOUT_KEY) === "force" ? "force" : "rings";
  } catch {
    return "rings";
  }
}

function saveLayoutMode(mode: LayoutMode): void {
  try {
    localStorage.setItem(LAYOUT_KEY, mode);
  } catch {
    // storage unavailable (private mode) — the toggle still works per render
  }
}

let cytoscapeLoader: Promise<CytoscapeCtor> | null = null;

export function loadCytoscape(): Promise<CytoscapeCtor> {
  if (cytoscapeLoader === null) {
    cytoscapeLoader = new Promise((resolve, reject) => {
      const w = window as unknown as { cytoscape?: CytoscapeCtor };
      if (w.cytoscape) {
        resolve(w.cytoscape);
        return;
      }
      const s = document.createElement("script");
      // Relative: the bundle is served under /app/, beside this asset.
      s.src = "cytoscape.min.js";
      s.onload = () => {
        if (w.cytoscape) resolve(w.cytoscape);
        else reject(new Error("cytoscape.min.js loaded but exposed no global"));
      };
      s.onerror = () => {
        cytoscapeLoader = null; // allow retry on next render
        reject(new Error("Failed to load cytoscape.min.js (rebuild dist/?)"));
      };
      document.head.appendChild(s);
    });
  }
  return cytoscapeLoader;
}

// ---------------------------------------------------------------------------
// Params → hash fragment (the #/browse deep-link vocabulary)
// ---------------------------------------------------------------------------

export function hashParams(p: GraphParams): Record<string, string> {
  const out: Record<string, string> = { scope: p.scope };
  if (p.subject_id) out.subject_id = p.subject_id;
  if (p.q) out.q = p.q;
  if (p.inconsistency_id) out.inconsistency_id = p.inconsistency_id;
  if (p.manifest) out.manifest = p.manifest;
  if (p.section) out.section = p.section;
  if (p.hops !== undefined && p.hops !== 1) out.hops = String(p.hops);
  if (p.history) out.history = "true";
  if (p.as_of) out.as_of = p.as_of;
  if (p.max_nodes !== undefined) out.max_nodes = String(p.max_nodes);
  // The overview vocabulary. An unset view is the route's default.
  if (p.view) out.view = p.view;
  if (p.part) out.part = p.part;
  if (p.part && p.part_kind) out.part_kind = p.part_kind;
  // A part of a part.
  if (p.part && p.depth === 2) out.depth = "2";
  return out;
}

export interface RenderGraphOptions {
  /**
   * Show the as-of scrubber (default true — the Browse route). The inline
   * query-page render passes false: time travel re-anchors the whole route,
   * which is a Browse concern, not an under-the-answer widget.
   */
  showScrubber?: boolean;
}

export function renderGraph(
  view: HTMLElement,
  p: GraphParams,
  data: GraphData,
  cytoscape: CytoscapeCtor,
  opts: RenderGraphOptions = {},
): void {
  const showScrubber = opts.showScrubber !== false;
  const P: Record<string, GraphParticleInfo> = data.particles ?? {};

  // A part opened from an overview is drawn without its anchor (
  // §1). Every subject of the part is a neighbour of the anchor, so a line
  // to it from each says nothing, and they all cross the middle. The
  // payload still carries the anchor and its links: this is a choice of
  // what to draw. The page offers no way to draw them: the owner read the
  // picture with them and found it no help.
  const anchorId = data.scope_ref;
  const openedPart =
    data.scope_type === "subject" && (data.groups ?? []).length === 1
      ? (data.groups ?? [])[0]
      : undefined;
  const anchorNode = openedPart ? data.nodes.find((n) => n.subject_id === anchorId) : undefined;
  const anchorName = anchorNode?.label ?? anchorId;
  const hideAnchor = anchorNode !== undefined;
  const drawn = hideAnchor ? data.nodes.filter((n) => n.subject_id !== anchorId) : data.nodes;
  const touchesAnchor = (source: string, target: string): boolean =>
    hideAnchor && (source === anchorId || target === anchorId);

  // --- header: meta + history toggle -------------------------------------
  const head = el("div", "graph-head");
  // Scope is stated once, by name: the line above an opened
  // part already names it, so this line gives its counts alone.
  const linksAmong = (data.links ?? []).filter((l) => !touchesAnchor(l.source, l.target)).length;
  const metaBits = hideAnchor
    ? [`${drawn.length} subjects · ${linksAmong} links among them`]
    : [
        `${data.nodes.length} subjects · ${data.edges.length} edges · ${Object.keys(P).length} particles`,
        ...(openedPart ? [] : [scopeText(data, p.hops ?? 1)]),
      ];
  if (data.as_of) metaBits.push(`as of ${String(data.as_of).slice(0, 10)}`);
  head.appendChild(el("div", "graph-meta", metaBits.join(" · ")));

  const ghostIds = Object.keys(P).filter((id) => P[id].ghost);
  let showGhosts = true;
  let histToggle: HTMLInputElement | null = null;
  if (ghostIds.length) {
    const label = el("label", "hist");
    histToggle = document.createElement("input");
    histToggle.type = "checkbox";
    histToggle.checked = true;
    label.append(histToggle, document.createTextNode(" show history (ghosts)"));
    head.appendChild(label);
  }
  let layoutMode = loadLayoutMode();
  const layoutLabel = el("label", "hist");
  const layoutToggle = document.createElement("input");
  layoutToggle.type = "checkbox";
  layoutToggle.checked = layoutMode === "force";
  layoutToggle.title =
    "Force-directed (cose) layout, seeded from the deterministic layout — " +
    "pulls connected subjects together instead of ring placement";
  layoutLabel.append(layoutToggle, document.createTextNode(" force layout"));
  head.appendChild(layoutLabel);
  view.appendChild(head);

  // --- notices: one line, and only when something is left out --
  const notices = noticeBar(data);
  if (notices) view.appendChild(notices);

  // --- as-of scrubber -----------------------------
  // Each slider release re-issues GET /graph at that instant; the SERVER
  // recomputes every epistemic quantity per T (visibility + decay
  // move to T, judgment stays current). The client only picks the T: the
  // slider bounds come from the render's own timestamps, not from any
  // epistemic computation. Clicking a tick opens the change listing for that
  // day in the detail panel (wired below, after the panel exists).
  let inspectInstant: (day: string) => void = () => {};
  if (showScrubber) {
    const scrubber = buildScrubber(data, p, (day) => inspectInstant(day));
    if (scrubber) view.appendChild(scrubber);
  }

  // --- canvas + panel ------------------------------------------------------
  const wrap = el("div", "graph-wrap");
  const cyEl = el("div", "cy");
  const panel = el("aside", "gpanel");
  wrap.append(cyEl, panel);
  view.appendChild(wrap);
  view.appendChild(legend(data.scope_type, hideAnchor ? anchorName : undefined));

  // --- elements, straight from the server payload (no epistemic math) -----
  const succOf: Record<string, string> = {};
  const predOf: Record<string, string> = {};
  for (const s of data.supersessions ?? []) {
    succOf[s.predecessor_id] = s.successor_id;
    predOf[s.successor_id] = s.predecessor_id;
  }

  // Structural mass per subject — how many rendered particles touch it
  // (cargo, including the truncated tail, plus incident edges). Drives the
  // node-size encoding together with utility; structural counting only, no
  // epistemic math.
  const massOf: Record<string, number> = {};
  for (const n of data.nodes) {
    massOf[n.subject_id] = (n.cargo ?? []).length + (n.cargo_truncated ?? 0);
  }
  // The engine's exact count per rendered pair (a subject scope with
  // neighbour links): every particle on the pair, including the ones the
  // per-link cap left out of this render. Without it a pair counts what
  // arrived.
  const linkOf: Record<string, { count: number; truncated: number }> = {};
  for (const link of data.links ?? []) {
    linkOf[pairKey(link.source, link.target)] = {
      count: link.particle_count,
      truncated: link.truncated ?? 0,
    };
    massOf[link.source] = (massOf[link.source] ?? 0) + link.particle_count;
    massOf[link.target] = (massOf[link.target] ?? 0) + link.particle_count;
  }
  const seenOnPair = new Set<string>();
  for (const e of data.edges ?? []) {
    if (!P[e.particle_id]) continue;
    const counted = linkOf[pairKey(e.source, e.target)] !== undefined && !P[e.particle_id].ghost;
    const once = `${e.particle_id}|${pairKey(e.source, e.target)}`;
    if (counted || seenOnPair.has(once)) continue;
    seenOnPair.add(once);
    massOf[e.source] = (massOf[e.source] ?? 0) + 1;
    massOf[e.target] = (massOf[e.target] ?? 0) + 1;
  }

  // What label placement needs per subject node: its text measured once at a
  // 1px font, its size and its priority. Belief nodes (the evidence scope)
  // are absent on purpose: their label is the node, so it always draws.
  const measure = textMeasurer();
  const labelInfo: Record<
    string,
    {
      words: number[];
      space: number;
      /** Width of the contested mark alone at a 1px font; 0 when not contested. */
      mark: number;
      size: number;
      priority: number;
      side: [number, number];
    }
  > = {};

  const elements: Record<string, unknown>[] = [];
  for (const n of drawn) {
    const label = (n.label ?? n.subject_id) + (n.contested ? " ⚠" : "");
    const mass = massOf[n.subject_id] ?? 0;
    const size = nodeSize(mass, n.utility_score ?? 0);
    labelInfo[n.subject_id] = {
      words: label.split(/\s+/).filter(Boolean).map(measure),
      space: measure(" "),
      mark: n.contested ? measure("⚠") : 0,
      size,
      priority: labelPriority(n.hop ?? 0, Boolean(n.contested), mass),
      side: [0, 1],
    };
    elements.push({
      group: "nodes",
      data: {
        id: n.subject_id,
        label,
        // What a subject shows when its label loses its spot: nothing, or
        // the contested mark alone where that still fits.
        short: n.contested ? "⚠" : "",
        hop: n.hop ?? 0,
        size,
        shade: nodeShade(n.max_effective_confidence ?? 0),
        border: (n.hop ?? 0) === 0 ? 3 : 1.5,
      },
    });
  }
  // One drawn line per subject pair and line kind (graphMarks.bundleEdges):
  // width says how many particles join the pair, and every other encoding is
  // the best-supported member's, so a bundle of one draws exactly as before.
  const bundles: Record<string, EdgeBundle> = {};
  // How many particles each drawn line stands for. The particles the cap left
  // out are current ones, so they count on the pair's current line: the one
  // with the most members when a pair draws several line kinds.
  const standsFor: Record<string, number> = {};
  const allBundles = bundleEdges(data.edges ?? [], P);
  const primary: Record<string, number> = {};
  allBundles.forEach((b, i) => {
    if (b.ghost) return;
    const key = pairKey(b.source, b.target);
    const held = primary[key];
    if (held === undefined || b.particleIds.length > allBundles[held].particleIds.length) {
      primary[key] = i;
    }
  });
  allBundles.forEach((b, i) => {
    const key = pairKey(b.source, b.target);
    const extra = primary[key] === i ? (linkOf[key]?.truncated ?? 0) : 0;
    standsFor[`e${i}`] = b.particleIds.length + extra;
  });
  allBundles.forEach((b, i) => {
    const top = P[b.particleIds[0]];
    bundles[`e${i}`] = b;
    // A line to an anchor that is not drawn is not drawn either.
    if (touchesAnchor(b.source, b.target)) return;
    elements.push({
      group: "edges",
      classes: (b.ghost ? "ghost " : "") + (b.hit ? "hit" : ""),
      data: {
        id: `e${i}`,
        source: b.source,
        target: b.target,
        particleId: b.particleIds[0],
        width: bundleWidth(standsFor[`e${i}`]) + (b.hit ? 1.5 : 0),
        opacity: Math.max(0.08, top.effective_confidence),
        lstyle: edgeLineStyle(b.kind),
        label: b.contested ? "⚠" : b.kind === "RETRACTED" ? "☒" : "",
      },
    });
  });

  // The evidence scope draws the conflict itself: the INCONSISTENCY record
  // and each disputant as belief nodes, joined by "disputes" edges, and each
  // disputant tied to whichever of its subjects this render carries. Without
  // this a conflict between subject-less beliefs (common for records that
  // predate subject binding) left an empty canvas. Structure only: the node
  // shade is the server's effective confidence, as everywhere else.
  if (data.scope_type === "inconsistency") {
    const anchorId = data.scope_ref;
    const subjectIds = new Set(data.nodes.map((n) => n.subject_id));
    const foreground = Object.keys(P).filter((pid) => P[pid].retrieval_hit);
    for (const pid of foreground) {
      const info = P[pid];
      const isAnchor = pid === anchorId;
      elements.push({
        group: "nodes",
        classes: isAnchor ? "belief anchor" : "belief",
        data: {
          id: `belief:${pid}`,
          particleId: pid,
          label: isAnchor
            ? "INCONSISTENCY"
            : (info.contested ? "⚠ " : "") + clip(info.content, 90),
          hop: 0,
          size: isAnchor ? 26 : 34,
          shade: nodeShade(info.effective_confidence),
          border: 2,
        },
      });
    }
    for (const pid of foreground) {
      if (pid === anchorId || !P[anchorId]) continue;
      elements.push({
        group: "edges",
        classes: "dispute",
        data: {
          id: `dispute:${pid}`,
          source: `belief:${anchorId}`,
          target: `belief:${pid}`,
          particleId: pid,
          width: 2.5,
          opacity: 1,
          lstyle: edgeLineStyle(edgeKind(P[pid].status)),
          label: "disputes",
        },
      });
      for (const sid of P[pid].subject_ids ?? []) {
        if (!subjectIds.has(sid)) continue;
        elements.push({
          group: "edges",
          classes: "about",
          data: {
            id: `about:${pid}:${sid}`,
            source: `belief:${pid}`,
            target: sid,
            particleId: pid,
            width: 1,
            opacity: 0.6,
            lstyle: "dotted",
            label: "",
          },
        });
      }
    }
  }

  // Colours come from the design tokens (design/tokens.css) resolved for the
  // active theme; Cytoscape needs concrete strings, so read them at render.
  const C = {
    label: tokenValue("--p-text"),
    nodeBorder: tokenValue("--p-graph-node-border"),
    edge: tokenValue("--p-graph-edge"),
    edgeGhost: tokenValue("--p-graph-edge-ghost"),
    edgeLabel: tokenValue("--p-badge-contested"),
    hit: tokenValue("--p-badge-hit"),
    bg: tokenValue("--p-surface") || tokenValue("--p-bg"),
  };
  // The evidence scope's belief nodes and dispute edges. Only that scope
  // carries the rules: Cytoscape warns about `height: "label"` each time a
  // sheet holding it is applied.
  // Its text follows the zoom only as far as the old cap: a belief box is a
  // fixed 150 units wide, so past that the words no longer fit in it.
  const evidenceFont = (m: LabelMetrics): number => Math.min(m.font, 66) - 1;
  const evidenceRules = (m: LabelMetrics): Record<string, unknown>[] => [
    {
      selector: "node.belief",
      style: {
        shape: "round-rectangle",
        width: 150,
        height: "label",
        padding: "8px",
        "text-valign": "center",
        "text-margin-y": 0,
        "text-max-width": 140,
        "font-size": evidenceFont(m),
        "text-background-opacity": 0,
      },
    },
    {
      selector: "node.anchor",
      style: {
        shape: "diamond",
        width: 30,
        height: 30,
        padding: "0px",
        "text-valign": "bottom",
        "text-margin-y": 4,
        "background-color": C.edgeLabel,
      },
    },
    {
      selector: "edge.dispute",
      style: {
        "line-color": C.edgeLabel,
        color: C.edgeLabel,
        "font-size": evidenceFont(m),
        "text-background-color": C.bg,
        "text-background-opacity": 1,
      },
    },
  ];
  // The stylesheet is rebuilt whole for each label size (labelMetrics) and
  // swapped in with fromJson. Appending a rule per zoom step instead would
  // grow the sheet without bound and, being later in the sheet, would
  // override the belief-node rules below.
  const sheet = (m: LabelMetrics): Record<string, unknown>[] => [
    {
      selector: "node",
      style: {
        label: "data(label)",
        "font-size": m.font,
        color: C.label,
        "text-valign": "bottom",
        "text-margin-y": m.margin,
        "text-wrap": "wrap",
        "text-max-width": m.wrap,
        width: "data(size)",
        height: "data(size)",
        "background-color": "data(shade)",
        "border-width": "data(border)",
        "border-color": C.nodeBorder,
        // A light backing: labels cross edges, most of all at the anchor.
        "text-background-color": C.bg,
        "text-background-opacity": 0.6,
        "text-background-padding": "1px",
      },
    },
    // Which side of its node a label sits on (orientLabels); below is the
    // default, set by the rule above.
    { selector: "node.lh-l", style: { "text-halign": "left", "text-margin-x": -m.margin } },
    { selector: "node.lh-r", style: { "text-halign": "right", "text-margin-x": m.margin } },
    { selector: "node.lv-t", style: { "text-valign": "top", "text-margin-y": -m.margin } },
    { selector: "node.lv-c", style: { "text-valign": "center", "text-margin-y": 0 } },
    // A label that lost its spot (placeLabels) ...
    { selector: "node.lbl-off", style: { label: "data(short)" } },
    { selector: "node.lbl-none", style: { label: "" } },
    // ... comes back, on a backing, while the pointer is on its node or the
    // node is the one open in the panel.
    {
      selector: "node.hover, node.picked",
      style: {
        label: "data(label)",
        "text-background-color": C.bg,
        "text-background-opacity": 0.9,
        "text-background-padding": "2px",
        "z-index": 10,
      },
    },
    {
      selector: "edge",
      style: {
        "curve-style": "bezier",
        "control-point-step-size": 16,
        width: "data(width)",
        "line-color": C.edge,
        opacity: "data(opacity)",
        "line-style": "data(lstyle)",
        label: "data(label)",
        "font-size": m.font + 1,
        color: C.edgeLabel,
      },
    },
    { selector: "edge.hit", style: { "line-color": C.hit } },
    ...(data.scope_type === "inconsistency" ? evidenceRules(m) : []),
    { selector: "edge.ghost", style: { "line-color": C.edgeGhost } },
    { selector: ".hidden", style: { display: "none" } },
    // The kind control of an opened part: subjects of another
    // class step back.
    { selector: "node.other-kind", style: { opacity: 0.18 } },
  ];
  let metrics = labelMetrics(1);
  const cy = cytoscape({
    container: cyEl,
    elements,
    // Layout runs explicitly below; fit:false keeps the init layout from
    // resetting the viewport (see exporters/graph/render.py, same glue).
    layout: { name: "preset", fit: false },
    style: sheet(metrics),
  });

  // The kind control of an opened part: the classes its
  // subjects carry, each its effective class (the stored class, else the
  // Wikidata class). A chip matches a subject whose stored or Wikidata class
  // is its value. Choosing one dims the subjects it does not
  // match; it names no class of its own and changes no encoding.
  if (openedPart) {
    const classOf: Record<string, string> = {};
    const wikidataOf: Record<string, string> = {};
    const totals: Record<string, number> = {};
    let unclassed = 0;
    for (const n of data.nodes) {
      if (n.subject_id === anchorId) continue;
      const kind = n.subject_class ?? "";
      classOf[n.subject_id] = kind;
      wikidataOf[n.subject_id] = n.wikidata_class ?? "";
      const values = new Set([kind, n.wikidata_class ?? ""].filter((v) => v !== ""));
      for (const v of values) totals[v] = (totals[v] ?? 0) + 1;
      if (!kind) unclassed += 1;
    }
    const present = Object.keys(totals).sort();
    if (present.length) {
      const row = el("div", "kind-filter");
      row.appendChild(el("span", "kind-label", "kind"));
      const chips: Array<[string | null, HTMLButtonElement]> = [];
      const choose = (kind: string | null): void => {
        cy.batch(() => {
          cy.nodes().forEach((node) => {
            const id = node.id();
            const matches =
              classOf[id] === kind || (kind !== "" && wikidataOf[id] === kind);
            const other = kind !== null && id !== anchorId && !matches;
            node.toggleClass("other-kind", other);
          });
        });
        for (const [k, chip] of chips) chip.classList.toggle("on", k === kind);
      };
      const add = (kind: string | null, text: string): void => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "kind-chip";
        b.textContent = text;
        b.addEventListener("click", () => choose(kind));
        chips.push([kind, b]);
        row.appendChild(b);
      };
      add(null, "all");
      for (const kind of present) add(kind, `${kind} ${totals[kind]}`);
      if (unclassed) add("", `none ${unclassed}`);
      chips[0][1].classList.add("on");
      head.appendChild(row);
    }
  }

  // Deterministic layouts: concentric hop rings for subject
  // scope; a circle in retrieval-rank order for query scope. The opt-in
  // force layout runs cose ON TOP of the deterministic placement
  // (randomize:false), so it stays a pure function of the render too.
  // The rings do not reserve room for labels. The room a label gets on
  // screen is the ring's circumference over its node count, whatever the
  // spacing, so reserving it bought no extra labels and pushed the fit so
  // far out that the nodes themselves became specks. Labels are placed by
  // priority instead (placeLabels below).
  //
  // A subject scope is placed by graphMarks.ringPositions: the
  // engine lists the subjects in ring order, each of its groups takes one
  // sector of its hop's band, and a crowded hop uses several tracks. The
  // track count depends on the canvas size, so the layout remembers the size
  // it was made for and is made again when that changes.
  const ringNodes: RingNode[] = drawn.map((n) => ({
    id: n.subject_id,
    hop: n.hop ?? 0,
    cluster: n.cluster ?? null,
  }));
  let laidOutFor = "";
  const canvasSize = (): [number, number] => [cyEl.clientWidth || 960, cyEl.clientHeight || 480];
  const ringsLayout = (): Record<string, unknown> => {
    if (data.scope_type === "subject") {
      const [width, height] = canvasSize();
      return {
        name: "preset",
        positions: ringPositions(ringNodes, width, height, hideAnchor).positions,
        animate: false,
        fit: false,
      };
    }
    return {
      name: "circle",
      animate: false,
      spacingFactor: 1.2,
      nodeDimensionsIncludeLabels: false,
      fit: false,
    };
  };
  // The ring positions follow the canvas size; the force layout does not,
  // and is too slow to run again each time the panel opens. A reader who has
  // dragged a node has taken the placement over, and keeps it.
  let dragged = false;
  const ringsFollowCanvas = (): boolean =>
    layoutMode === "rings" && !dragged && laidOutFor !== canvasSize().join("x");
  const runLayout = (): void => {
    laidOutFor = canvasSize().join("x");
    dragged = false;
    // Every label back on first, at its zoom-1 size: a layout that measures
    // labels (the force layout does) must measure the same ones at the same
    // size whatever the last placement hid and however far the view is
    // zoomed out. Counter-scaled labels are many times larger in canvas
    // units, and measuring those blew the force layout apart.
    metrics = labelMetrics(1);
    cy.style().fromJson(sheet(metrics)).update();
    cy.batch(() =>
      cy.nodes().forEach((n) => {
        n.toggleClass("lbl-off", false);
        n.toggleClass("lbl-none", false);
      }),
    );
    cy.layout(ringsLayout()).run();
    orientLabels(layoutMode === "rings");
    if (layoutMode === "force") {
      cy.layout({
        name: "cose",
        animate: false,
        randomize: false,
        fit: false,
        nodeDimensionsIncludeLabels: true,
        idealEdgeLength: 110,
        nodeOverlap: 20,
        nodeRepulsion: 1200000,
        gravity: 10,
      }).run();
    }
  };
  runLayout();
  layoutToggle.addEventListener("change", () => {
    layoutMode = layoutToggle.checked ? "force" : "rings";
    saveLayoutMode(layoutMode);
    runLayout();
    fitView();
  });
  // The canvas has no size until the browser has laid the page out, and a
  // fit against a sizeless canvas does nothing: retry per frame until one
  // lands (same workaround as the static export).
  let fitTries = 0;
  // The view the last fit set, or null before any fit has landed.
  let fitted: { zoom: number; x: number; y: number } | null = null;
  const fitLoop = (): void => {
    cy.resize();
    fitTries += 1;
    if (cyEl.clientWidth && ringsFollowCanvas()) runLayout();
    if (!fitView() && fitTries < 300) requestAnimationFrame(fitLoop);
  };
  fitLoop();

  // Labels follow the zoom in two steps. First the text is counter-scaled
  // (labelMetrics): font-size is in canvas units, so a fit that zooms out a
  // large render would shrink it to specks. Then the labels are placed: the
  // anchor first, then contested subjects, then the heaviest, each kept only
  // if its box clears the ones already kept. The rest draw no label until
  // the reader zooms in, hovers the node or opens it.
  //
  // On the ring layouts each label sits on the side of its node that faces
  // away from the centre, clear of the spokes; on the force layout, where
  // there is no centre, below the node.
  function orientLabels(radial: boolean): void {
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    cy.nodes().forEach((n) => {
      const at = n.position();
      minX = Math.min(minX, at.x);
      maxX = Math.max(maxX, at.x);
      minY = Math.min(minY, at.y);
      maxY = Math.max(maxY, at.y);
    });
    const cx = (minX + maxX) / 2;
    const cyMid = (minY + maxY) / 2;
    cy.batch(() =>
      cy.nodes().forEach((n) => {
        const info = labelInfo[n.id()];
        if (!info) return;
        const at = n.position();
        info.side = radial ? outwardSide(at.x - cx, at.y - cyMid) : [0, 1];
        n.toggleClass("lh-l", info.side[0] < 0);
        n.toggleClass("lh-r", info.side[0] > 0);
        n.toggleClass("lv-t", info.side[1] < 0);
        n.toggleClass("lv-c", info.side[1] === 0);
      }),
    );
  }
  function placeLabels(): void {
    const z = cy.zoom();
    if (!z || !Number.isFinite(z)) return;
    const font = metrics.font * z;
    const width = cyEl.clientWidth;
    const height = cyEl.clientHeight;
    const inside = (b: { x: number; y: number; w: number; h: number }): boolean =>
      b.x >= 0 && b.y >= 0 && b.x + b.w <= width && b.y + b.h <= height;
    const cands: LabelOption[] = [];
    const sidesOf: Record<string, LabelSide[]> = {};
    const marks: LabelCandidate[] = [];
    // The nodes themselves are taken: with several tracks a label on an inner
    // track would otherwise sit on top of a node of the next one.
    const taken: Box[] = [];
    cy.nodes().forEach((n) => {
      const info = labelInfo[n.id()];
      if (!info) return;
      const at = n.renderedPosition();
      const half = (info.size * z) / 2;
      taken.push({ x: at.x - half, y: at.y - half, w: 2 * half, h: 2 * half });
      const text = wrappedSize(info.words, info.space, font, metrics.wrap * z, font * LINE_HEIGHT);
      const reach = (info.size * z) / 2 + metrics.margin * z;
      const head = { id: n.id(), priority: info.priority };
      // A label prefers the side its node faces (orientLabels) and may take
      // any other, nearest first. A box that would hang over the edge of the
      // canvas is not offered.
      const sides: LabelSide[] = [];
      const boxes: Box[] = [];
      for (const side of sideOrder(info.side)) {
        const box = labelBox(at.x, at.y, reach, text.w, text.h, side);
        if (!inside(box)) continue;
        sides.push(side);
        boxes.push(box);
      }
      sidesOf[n.id()] = sides;
      cands.push({ ...head, boxes });
      if (info.mark > 0) {
        const mark = labelBox(at.x, at.y, reach, info.mark * font, font * LINE_HEIGHT, info.side);
        if (inside(mark)) marks.push({ ...head, ...mark });
      }
    });
    // Full labels first; then, in the room they leave, the contested mark
    // alone for each contested subject whose label lost its spot.
    const keep = placeLabelBoxes(cands, 2, taken);
    const kept = cands.flatMap((c) => {
      const at = keep.get(c.id);
      return at === undefined ? [] : [c.boxes[at]];
    });
    const keepMark = pickLabels(
      marks.filter((c) => !keep.has(c.id)),
      2,
      [...taken, ...kept],
    );
    cy.batch(() =>
      cy.nodes().forEach((n) => {
        const info = labelInfo[n.id()];
        if (!info) return;
        const at = keep.get(n.id());
        const full = at !== undefined;
        n.toggleClass("lbl-off", !full);
        n.toggleClass("lbl-none", !full && !keepMark.has(n.id()));
        // A placed label sits on the side it took; an unplaced one keeps the
        // side its node faces, which is where its mark or hover label goes.
        const side = full ? sidesOf[n.id()][at] : info.side;
        n.toggleClass("lh-l", side[0] < 0);
        n.toggleClass("lh-r", side[0] > 0);
        n.toggleClass("lv-t", side[1] < 0);
        n.toggleClass("lv-c", side[1] === 0);
      }),
    );
  }
  function syncLabels(): void {
    const z = cy.zoom();
    if (!z || !Number.isFinite(z)) return;
    const next = labelMetrics(z);
    if (next.font !== metrics.font) {
      metrics = next;
      cy.style().fromJson(sheet(metrics)).update();
    }
    placeLabels();
  }
  // Fit the nodes, not the labels, leaving a margin for labels around them
  // (graphMarks.canvasFit). Fitting the labels too let a few long names
  // shrink the whole picture; a label that does not fit the margin waits
  // for a hover or a zoom instead. False while the canvas has no size yet.
  function fitView(): boolean {
    const b = { x1: Infinity, y1: Infinity, x2: -Infinity, y2: -Infinity };
    cy.nodes().forEach((n) => {
      const at = n.position();
      b.x1 = Math.min(b.x1, at.x - n.width() / 2);
      b.x2 = Math.max(b.x2, at.x + n.width() / 2);
      b.y1 = Math.min(b.y1, at.y - n.height() / 2);
      b.y2 = Math.max(b.y2, at.y + n.height() / 2);
    });
    const view = canvasFit(b, cyEl.clientWidth, cyEl.clientHeight);
    if (!view) return false;
    cy.viewport(view);
    fitted = { zoom: cy.zoom(), x: cy.pan().x, y: cy.pan().y };
    syncLabels();
    return true;
  }
  // Zooming resizes the labels, and panning or resizing the canvas (the
  // detail panel opening, the window changing) moves its edge under them,
  // so each places the labels again.
  let labelRaf = 0;
  const scheduleLabels = (): void => {
    if (labelRaf) return;
    labelRaf = requestAnimationFrame(() => {
      labelRaf = 0;
      syncLabels();
    });
  };
  cy.on("viewport", scheduleLabels);
  // The canvas changes size when the detail panel opens or closes and when
  // the window does. While the reader has not moved the view since the last
  // fit, a new size gets a new fit: the panel opening would otherwise cut
  // the picture off at its edge. Once they have zoomed or panned, the view
  // is theirs and only the labels are re-placed. A canvas that had no size
  // until now (the fit loop above gave up while it was hidden) is fitted.
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => {
      // Leaving the view detaches the canvas, which fires once more at size
      // zero: there is nothing to fit, and a layout run then throws.
      if (!cyEl.isConnected) return;
      cy.resize();
      const untouched =
        fitted !== null &&
        cy.zoom() === fitted.zoom &&
        cy.pan().x === fitted.x &&
        cy.pan().y === fitted.y;
      if (untouched || (fitted === null && fitTries >= 300)) {
        if (ringsFollowCanvas()) runLayout();
        fitView();
      } else {
        scheduleLabels();
      }
    }).observe(cyEl);
  }
  syncLabels();
  cy.on("dragfree", "node", () => {
    dragged = true;
  });
  cy.on("mouseover", "node", (ev) => (ev.target as CyEle).toggleClass("hover", true));
  cy.on("mouseout", "node", (ev) => (ev.target as CyEle).toggleClass("hover", false));

  // --- history toggle ------------------------------------------------------
  let panelSubject: string | null = null;
  if (histToggle) {
    histToggle.addEventListener("change", () => {
      showGhosts = histToggle.checked;
      cy.edges().forEach((e) => {
        const info = P[e.data("particleId")];
        if (info && info.ghost) e.toggleClass("hidden", !showGhosts);
      });
      if (panelSubject) showSubject(panelSubject);
    });
  }

  // --- detail panel (text via textContent: particle content is untrusted) --
  const chainOf = (pid: string): string[] => {
    let head_ = pid;
    while (predOf[head_]) head_ = predOf[head_];
    const chain = [head_];
    while (succOf[head_]) {
      head_ = succOf[head_];
      chain.push(head_);
    }
    return chain;
  };

  const particleRow = (pid: string): HTMLElement => {
    const info = P[pid];
    const row = el(
      "div",
      "prow" + (info.ghost ? " ghost" : "") + (info.retrieval_hit ? " hit" : ""),
    );
    const head_ = el("div");
    const chip = el("span", `chip ${info.status}`, statusText(info.status, info.status_reason));
    const note = reasonNote(info.status_reason);
    if (note) chip.title = note;
    head_.appendChild(chip);
    if (info.contested) {
      const bases = (info.contested.bases ?? []).join("+");
      const c = el("span", "chip contested", `contested: ${bases}`);
      let t = `bases: ${(info.contested.bases ?? []).join(", ")}`;
      if (info.contested.inconsistency_id) t += `\nINCONSISTENCY ${info.contested.inconsistency_id}`;
      if (info.contested.caveat) t += `\n${info.contested.caveat}`;
      c.title = t;
      head_.appendChild(c);
    }
    if (info.retrieval_hit) head_.appendChild(el("span", "chip hitchip", "retrieval hit"));
    row.appendChild(head_);
    row.appendChild(
      el("div", "content", (info.status === "RETRACTED" ? "☒ " : "") + info.content),
    );
    const bar = el("div", "bar");
    const fill = document.createElement("i");
    fill.style.width = `${Math.round(100 * info.effective_confidence)}%`;
    fill.style.opacity = String(Math.max(0.25, info.effective_confidence));
    bar.appendChild(fill);
    row.appendChild(bar);
    row.appendChild(
      el(
        "div",
        "kv",
        `confidence ${info.confidence.toFixed(2)} → effective ` +
          `${info.effective_confidence.toFixed(2)}` +
          ((info.utility_score ?? 0) > 0 ? ` · utility ${(info.utility_score ?? 0).toFixed(1)}` : "") +
          ` · asserted ${utcDay(info.asserted_at)}`,
      ),
    );
    if (info.contested) {
      // The chip's hover tooltip is invisible on touch and easy to miss —
      // spell the drill-down out as panel text. The INCONSISTENCY id links
      // to the contradiction's evidence render (scope=inconsistency):
      // the anchor record, both disputants with their true
      // statuses, their subjects and sources.
      const kv = el("div", "kv contested-kv");
      kv.appendChild(
        document.createTextNode(`contested — bases: ${(info.contested.bases ?? []).join(", ")}`),
      );
      if (info.contested.inconsistency_id) {
        const iid = info.contested.inconsistency_id;
        kv.appendChild(document.createTextNode(" · "));
        const a = el("a", "subject-link", `INCONSISTENCY ${iid.slice(0, 8)} — show the conflict`);
        a.addEventListener("click", () =>
          navigate("browse", { scope: "inconsistency", inconsistency_id: iid }),
        );
        kv.appendChild(a);
        kv.appendChild(document.createTextNode(" · "));
        kv.appendChild(resolveLink(iid, "resolve it →"));
      }
      if (info.contested.caveat) {
        kv.appendChild(document.createTextNode(` · ${info.contested.caveat}`));
      }
      row.appendChild(kv);
    }
    if (info.status === "INCONSISTENCY") {
      // The open conflict's own record: its card in Curate is where it is
      // settled (keep one claim, keep both, discard both).
      const kv = el("div", "kv contested-kv");
      kv.appendChild(resolveLink(pid, "resolve this conflict in Curate →"));
      row.appendChild(kv);
    }
    if (info.as_of_note) {
      row.appendChild(
        el(
          "div",
          "kv",
          `as-of note: since retired (${info.as_of_note.status}, ` +
            `${utcDay(info.as_of_note.retired_at) || "undated"}, basis: ` +
            `${info.as_of_note.basis})`,
        ),
      );
    }
    const chain = chainOf(pid);
    if (chain.length > 1) {
      const c = el("div", "chain", "chain: ");
      chain.forEach((cid, i) => {
        if (i) c.appendChild(document.createTextNode(" ⟶ "));
        const a = el("a", "", cid.slice(0, 8) + (cid === pid ? " (this)" : ""));
        a.addEventListener("click", () => showParticle(cid));
        c.appendChild(a);
      });
      row.appendChild(c);
    } else if (info.supersedes) {
      // An ACTIVE belief that replaced an earlier one should say so even in
      // a current-only render (the predecessor itself loads with history).
      const c = el("div", "chain", `revises ${info.supersedes.slice(0, 8)} `);
      if (!p.history) {
        const a = el("a", "", "(show history)");
        a.addEventListener("click", () =>
          navigate("browse", hashParams({ ...p, history: true })),
        );
        c.appendChild(a);
      }
      row.appendChild(c);
    }
    if (info.source_uri && /^https?:\/\//.test(info.source_uri)) {
      const kv = el("div", "kv");
      const a = document.createElement("a");
      a.textContent = "source";
      a.href = info.source_uri;
      a.rel = "noopener noreferrer";
      a.target = "_blank";
      kv.appendChild(a);
      row.appendChild(kv);
    } else if (info.source_uri) {
      row.appendChild(el("div", "kv", `source: ${info.source_uri}`));
    }
    if ((info.subject_ids ?? []).length > 2) {
      row.appendChild(
        el(
          "div",
          "kv",
          `spans ${info.subject_ids.length} subjects (drawn as a pairwise clique)`,
        ),
      );
    }
    return row;
  };

  const showParticle = (pid: string): void => {
    pick(null);
    panelSubject = null;
    panel.className = "gpanel open";
    panel.replaceChildren(el("h2", "", `Particle ${pid.slice(0, 8)}`), particleRow(pid));
  };

  const showSubject = (sid: string): void => {
    const n = data.nodes.find((x) => x.subject_id === sid);
    if (!n) return;
    panelSubject = sid;
    panel.className = "gpanel open";
    panel.replaceChildren();
    panel.appendChild(el("h2", "", n.label ?? sid));
    const idRow = el("div", "sub");
    const code = el("code", "", n.subject_id);
    idRow.appendChild(code);
    idRow.appendChild(document.createTextNode(" "));
    // Re-anchor the render on this subject — a deep-link navigation, so the
    // hash (and any copied URL) always names what is on screen.
    if (!(data.scope_type === "subject" && sid === data.scope_ref)) {
      const anchor = el("a", "copyid", "anchor here");
      anchor.addEventListener("click", () =>
        navigate("browse", {
          scope: "subject",
          subject_id: sid,
          ...(p.as_of ? { as_of: p.as_of } : {}),
          ...(p.history ? { history: "true" } : {}),
        }),
      );
      idRow.appendChild(anchor);
    }
    panel.appendChild(idRow);
    panel.appendChild(
      el(
        "div",
        "sub",
        (n.subject_class ? `${n.subject_class} · ` : "") +
          `hop ${n.hop ?? 0} · best-supported claim ` +
          `${(n.max_effective_confidence ?? 0).toFixed(2)}` +
          ((n.utility_score ?? 0) > 0
            ? ` · utility evidence ${(n.utility_score ?? 0).toFixed(1)}`
            : ""),
      ),
    );
    let listed = 0;
    for (const pid of n.cargo ?? []) {
      const info = P[pid];
      if (!info || (info.ghost && !showGhosts)) continue;
      panel.appendChild(particleRow(pid));
      listed += 1;
    }
    const edgeParticles = Object.keys(P).filter(
      (pid) =>
        (P[pid].subject_ids ?? []).length >= 2 &&
        (P[pid].subject_ids ?? []).indexOf(sid) !== -1 &&
        (showGhosts || !P[pid].ghost),
    );
    if (anchorNode && sid !== anchorId) {
      // In an opened part the particles a subject shares with the anchor
      // come first, under the anchor's name: the count its line carried.
      const withAnchor = edgeParticles.filter(
        (pid) => (P[pid].subject_ids ?? []).indexOf(anchorId) !== -1,
      );
      const others = edgeParticles.filter((pid) => withAnchor.indexOf(pid) === -1);
      if (withAnchor.length) {
        panel.appendChild(el("div", "sub", `shared with ${anchorName} (${withAnchor.length}):`));
        for (const pid of withAnchor) panel.appendChild(particleRow(pid));
      }
      if (others.length) {
        panel.appendChild(
          el("div", "sub", `shared with other subjects of this part (${others.length}):`),
        );
        for (const pid of others) panel.appendChild(particleRow(pid));
      }
    } else if (edgeParticles.length) {
      panel.appendChild(el("div", "sub", "edges (multi-subject particles):"));
      for (const pid of edgeParticles) panel.appendChild(particleRow(pid));
    }
    if ((n.cargo_truncated ?? 0) > 0) {
      // A cap on a list is stated in the list.
      panel.appendChild(
        el(
          "div",
          "sub",
          `${shownOf(listed, listed + (n.cargo_truncated ?? 0), "claims")} ` +
            "(graph.max_particles_per_subject)",
        ),
      );
    }
    if (!listed && !edgeParticles.length) {
      panel.appendChild(el("div", "sub", "no particles on this lens"));
    }
  };

  // A pair joined by several particles opens the list of them, with the
  // best-supported first.
  const PAIR_CAP = 50;
  const nameOf = (sid: string): string =>
    data.nodes.find((x) => x.subject_id === sid)?.label ?? sid;
  const showPair = (b: EdgeBundle, total: number): void => {
    pick(null);
    panelSubject = null;
    panel.className = "gpanel open";
    panel.replaceChildren(el("h2", "", `${nameOf(b.source)} ↔ ${nameOf(b.target)}`));
    const what = b.ghost ? "retired particles" : "particles";
    panel.appendChild(el("div", "sub", `${total} ${what} link these two subjects`));
    const listed = b.particleIds.slice(0, PAIR_CAP);
    for (const pid of listed) panel.appendChild(particleRow(pid));
    if (total > listed.length) {
      // The engine renders a few particles per pair of neighbours and counts
      // them all; anchoring on either subject makes the pair one of the
      // anchor's own, which lists every one.
      panel.appendChild(
        el(
          "div",
          "sub",
          `${shownOf(listed.length, total, "particles")}, best supported first. ` +
            "Anchor on either subject to list them all.",
        ),
      );
    }
  };

  // The node open in the panel keeps its label, placed or not. Whatever
  // else takes the panel over (a particle, a pair, a day's changes) drops it.
  let picked: CyEle | null = null;
  const pick = (node: CyEle | null): void => {
    if (picked) picked.toggleClass("picked", false);
    picked = node;
    if (picked) picked.toggleClass("picked", true);
  };

  cy.on("tap", "node", (ev) => {
    const target = ev.target as CyEle;
    const pid = target.data("particleId");
    if (pid) showParticle(pid);
    else showSubject(target.id());
    pick(target);
  });
  cy.on("tap", "edge", (ev) => {
    const target = ev.target as CyEle;
    const b = bundles[target.id()];
    const total = standsFor[target.id()] ?? 1;
    if (b && total > 1) showPair(b, total);
    else showParticle(target.data("particleId"));
  });
  cy.on("tap", (ev) => {
    if (ev.target === (cy as unknown)) {
      panel.className = "gpanel";
      panelSubject = null;
      pick(null);
    }
  });

  // --- tick-click change listing -------------------------------------------
  // "The tick showed me something changed — what?" List, from this render's
  // payload, everything that carries that day: assertions (a revision's
  // successor shows its 'revises' chain) and known retirements. A change the
  // current lens doesn't carry (e.g. a retirement in a current-only render)
  // is disclosed as such, with history / as-of jumps to widen the lens.
  inspectInstant = (day: string): void => {
    pick(null);
    panelSubject = null;
    panel.className = "gpanel open";
    panel.replaceChildren(el("h2", "", `Changed on ${day}`));

    const actions = el("div", "sub");
    const jump = el("a", "copyid", `view render as of ${day}`);
    jump.addEventListener("click", () =>
      navigate("browse", hashParams({ ...p, as_of: day })),
    );
    actions.appendChild(jump);
    if (!p.history) {
      actions.appendChild(document.createTextNode(" · "));
      const hist = el("a", "copyid", "show history");
      hist.addEventListener("click", () =>
        navigate("browse", hashParams({ ...p, history: true })),
      );
      actions.appendChild(hist);
    }
    panel.appendChild(actions);

    const asserted = Object.keys(P).filter((pid) => utcDay(P[pid].asserted_at) === day);
    const retired = Object.keys(P).filter(
      (pid) => P[pid].as_of_note && utcDay(P[pid].as_of_note?.retired_at) === day,
    );
    // Cap each section: a store's initial-harvest day can carry hundreds of
    // assertions, and the panel is a drill-down, not a dump.
    const LIST_CAP = 30;
    const listSection = (label: string, pids: string[]): void => {
      if (!pids.length) return;
      panel.appendChild(el("div", "sub", `${label} (${pids.length}):`));
      for (const pid of pids.slice(0, LIST_CAP)) panel.appendChild(particleRow(pid));
      if (pids.length > LIST_CAP) {
        panel.appendChild(
          el("div", "sub", `…and ${pids.length - LIST_CAP} more ${label} this day`),
        );
      }
    };
    listSection("asserted", asserted);
    listSection("retired", retired);
    if (!asserted.length && !retired.length) {
      panel.appendChild(
        el(
          "div",
          "sub",
          "No rendered particle carries this instant — the change sits outside " +
            "this render's lens. Try 'show history' (retired beliefs) or view " +
            "the render as of this day.",
        ),
      );
    }
  };

  // The evidence scope's whole point is the conflict itself — open the panel
  // with the foreground listing immediately (the INCONSISTENCY anchor first,
  // then the disputants) instead of making the operator hunt for something
  // to tap. When the evidence predates subject binding there may be no nodes
  // at all (the engine disclosed it), so this panel IS the render.
  if (data.scope_type === "inconsistency") {
    const foreground = Object.keys(P).filter((pid) => P[pid].retrieval_hit);
    foreground.sort((x, y) =>
      x === data.scope_ref ? -1 : y === data.scope_ref ? 1 : x < y ? -1 : 1,
    );
    panel.className = "gpanel open";
    panel.replaceChildren(el("h2", "", "Conflict evidence"));
    panel.appendChild(
      el(
        "div",
        "sub",
        "The INCONSISTENCY record and the beliefs it disputes, with their " +
          "current statuses.",
      ),
    );
    for (const pid of foreground) panel.appendChild(particleRow(pid));
  }
}

// ---------------------------------------------------------------------------
// As-of scrubber: the slider maps [earliest assertion … now];
// releasing it navigates the deep link with as_of=<date> (or drops as_of at
// the "now" end), which re-renders the route via a fresh GET /graph — one
// re-query per instant, all epistemics recomputed server-side.
// ---------------------------------------------------------------------------

const DAY_MS = 24 * 60 * 60 * 1000;

/**
 * UTC calendar day of a timestamp string ("" when unparseable). The one day
 * convention across the graph render — scrubber ticks, the change listing,
 * and displayed dates — so an offset-bearing timestamp cannot render as one
 * day and match as another (as-of jumps are UTC-day granular).
 */
function utcDay(s: unknown): string {
  const t = Date.parse(String(s ?? ""));
  return Number.isNaN(t) ? "" : new Date(t).toISOString().slice(0, 10);
}

// Change instants discovered per scope, unioned across re-renders: an as-of
// render only carries the beliefs visible at its instant, so without this
// memory the tick marks (and slider bounds) ahead of T would vanish the
// moment you scrub back to T — leaving no visible way forward. Presentation
// state only (timestamps); keyed by scope so different renders don't mix.
const instantsByScope = new Map<string, Set<number>>();

export function buildScrubber(
  data: GraphData,
  p: GraphParams,
  onInspect: (day: string) => void,
): HTMLElement | null {
  const scopeKey = `${data.scope_type}:${data.scope_ref}`;
  let known = instantsByScope.get(scopeKey);
  if (!known) {
    known = new Set<number>();
    instantsByScope.set(scopeKey, known);
  }
  // Fold this render's timestamps into the scope's known change instants:
  // every rendered assertion, plus every known retirement crossing.
  for (const info of Object.values(data.particles ?? {})) {
    const t = Date.parse(String(info.asserted_at));
    if (!Number.isNaN(t)) known.add(t);
    if (info.as_of_note && info.as_of_note.retired_at) {
      const r = Date.parse(String(info.as_of_note.retired_at));
      if (!Number.isNaN(r)) known.add(r);
    }
  }

  // Bounds (presentation only): earliest known change instant up to now.
  let earliest = Number.NaN;
  for (const t of known) {
    if (!(t >= earliest)) earliest = t;
  }
  // An as-of render may have excluded everything — the slider must survive
  // an empty instant so the operator can scrub back out of it.
  if (p.as_of) {
    const t = Date.parse(p.as_of);
    if (!Number.isNaN(t) && !(t >= earliest)) earliest = t;
  }
  const now = Date.now();
  if (Number.isNaN(earliest) || now - earliest < 2 * DAY_MS) {
    return null; // nothing to scrub over
  }
  // Start the window a day before the first assertion so the leftmost stop
  // shows the pre-belief store (an empty render is an honest answer).
  const minT = earliest - DAY_MS;

  const wrap = el("div", "asof-scrub");
  const label = el("span", "asof-label");
  const slider = document.createElement("input");
  slider.type = "range";
  slider.min = "0";
  slider.max = "1000";
  slider.title =
    "As-of scrubber: tick marks are the render's belief-change " +
    "instants (assertions, supersessions, retirements)";

  const posFor = (t: number): number =>
    Math.round(((t - minT) / (now - minT)) * 1000);
  const tFor = (pos: number): number => minT + (pos / 1000) * (now - minT);
  const dateStr = (t: number): string => new Date(t).toISOString().slice(0, 10);

  // Tick marks at the known change instants (the per-scope union above) so
  // the operator scrubs to change points instead of hunting for them.
  // Rendered as explicit marks (native datalist ticks are invisibly faint on
  // the dark theme), and clickable: a tick jumps the render to its instant.
  // One tick per DAY, not per instant: a real store asserts most particles
  // at distinct second-level timestamps (a 227-particle render carries ~225
  // instants), which renders as an unreadable forest. Day granularity also
  // matches the as-of jump granularity. Each tick sits at its day's earliest
  // instant.
  const days = new Map<string, number>();
  for (const t of known) {
    if (t < minT || t > now) continue;
    const d = dateStr(t);
    const cur = days.get(d);
    if (cur === undefined || t < cur) days.set(d, t);
  }
  const ticksBar = el("div", "asof-ticks");
  for (const [d, t] of [...days.entries()].sort((a, b) => a[1] - b[1])) {
    const tick = el("span", "tick");
    tick.style.left = `${(posFor(t) / 1000) * 100}%`;
    tick.title = `belief change ${d} — click to list what changed`;
    // Click → the change listing in the detail panel (which offers the
    // "view render as of this day" jump); the slider itself stays the way
    // to move the whole render through time.
    tick.onclick = () => onInspect(d);
    ticksBar.appendChild(tick);
  }

  const current = p.as_of ? Date.parse(p.as_of) : now;
  slider.value = String(Number.isNaN(current) ? 1000 : posFor(current));
  label.textContent = p.as_of ? `as of ${dateStr(current)}` : "now";

  // Dragging previews the date locally; releasing issues the re-query.
  slider.addEventListener("input", () => {
    const pos = Number(slider.value);
    label.textContent = pos >= 1000 ? "now" : `as of ${dateStr(tFor(pos))}`;
  });
  slider.addEventListener("change", () => {
    const pos = Number(slider.value);
    const next: GraphParams = { ...p };
    if (pos >= 1000) {
      delete next.as_of;
    } else {
      next.as_of = dateStr(tFor(pos));
    }
    navigate("browse", hashParams(next));
  });

  const track = el("div", "scrub-track");
  track.append(slider, ticksBar);
  wrap.append(track, label);
  return wrap;
}

// ---------------------------------------------------------------------------
// Encoding helpers — geometry only; the epistemic values arrive from the
// server. Kept in lockstep with exporters/graph/render.py.
// ---------------------------------------------------------------------------

function nodeSize(mass: number, u: number): number {
  // Structural mass (particles on the subject: cargo + incident edges) sets
  // the base scale; utility evidence (the size encoding) adds on
  // top. Both log-scaled and capped so a hub can't dwarf the render.
  return Math.round(22 + Math.min(30, 9 * Math.log1p(mass)) + Math.min(24, 12 * Math.log1p(u)));
}

export function nodeShade(m: number): string {
  // Best-supported-claim aggregate → fill lightness. The ramp's ends are the
  // design tokens --p-graph-node-l-weak/-strong, which invert between themes
  // so "better supported" is always the higher-contrast end (darker on light,
  // lighter on dark — the exporter's light-canvas ramp is the light case).
  const weak = tokenPercent("--p-graph-node-l-weak");
  const strong = tokenPercent("--p-graph-node-l-strong");
  const t = Math.max(0, Math.min(1, m));
  const hue = tokenValue("--p-graph-node-hue") || "214";
  return `hsl(${hue}, 45%, ${Math.round(weak + (strong - weak) * t)}%)`;
}

/** One key for a pair of subjects, whichever way round it is given. */
function pairKey(a: string, b: string): string {
  return a <= b ? `${a}|${b}` : `${b}|${a}`;
}

/** Label line height, as a multiple of the font size (label placement). */
const LINE_HEIGHT = 1.15;

// Measures text at a 1px font in Cytoscape's default label face, for label
// placement. Without a 2D canvas it falls back to an average glyph width.
function textMeasurer(): (text: string) => number {
  const PROBE = 100;
  let ctx: CanvasRenderingContext2D | null = null;
  try {
    ctx = document.createElement("canvas").getContext("2d");
  } catch {
    ctx = null;
  }
  if (ctx) ctx.font = `${PROBE}px "Helvetica Neue", Helvetica, sans-serif`;
  return (text: string): number =>
    ctx ? ctx.measureText(text).width / PROBE : text.length * 0.56;
}

const LEGEND: ReadonlyArray<[string, string]> = [
  [
    "opacity",
    "effective confidence of the edge's best-supported particle " +
      "(server-computed; decay is literal fading)",
  ],
  ["edge width", "how many particles link the two subjects (click the edge to list them)"],
  ["solid / dashed / dotted", "ACTIVE / SUPERSEDED ghost / PROVENANCE_STALE"],
  ["☒", "RETRACTED tombstone"],
  ["⚠", "contested — open the panel for the fired bases"],
  ["node size", "particles on the subject + utility evidence (how often used)"],
  ["node shade", "best-supported claim shown on that subject (display aggregate)"],
  ["position", "subjects that share particles sit together (grouped by shared particles)"],
  ["labels", "the heaviest subjects that fit; hover a node or zoom in for the rest"],
  ["bold blue", "retrieval hit (query scope)"],
];

const CONFLICT_LEGEND: ReadonlyArray<[string, string]> = [
  ["◆ disputes", "the INCONSISTENCY record and the beliefs it names (boxes)"],
];

function legend(scopeType?: string, hiddenAnchor?: string): HTMLElement {
  const wrap = el("div", "graph-legend");
  const entries: Array<[string, string]> =
    scopeType === "inconsistency" ? [...CONFLICT_LEGEND, ...LEGEND] : [...LEGEND];
  if (hiddenAnchor) {
    entries.push([
      "not drawn",
      `${hiddenAnchor}: every subject of this part links to it`,
    ]);
  }
  for (const [mark, meaning] of entries) {
    const span = el("span");
    span.appendChild(el("b", "", mark));
    span.appendChild(document.createTextNode(` ${meaning}`));
    wrap.appendChild(span);
  }
  return wrap;
}

// ---------------------------------------------------------------------------
// Small DOM helpers
// ---------------------------------------------------------------------------

function clip(text: string, max: number): string {
  return text.length <= max ? text : `${text.slice(0, max - 1)}…`;
}

/**
 * A link from an open conflict to the card that settles it: `#/curate?card=…`
 * names the card's key, which the feed looks up with `GET /curation/cards/{key}`.
 */
function resolveLink(inconsistencyId: string, text: string): HTMLElement {
  const a = document.createElement("a");
  a.className = "subject-link";
  a.textContent = text;
  a.href = routeHash("curate", { card: conflictCardKey(inconsistencyId) });
  return a;
}

function el(tag: string, cls?: string, text?: string): HTMLElement {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
