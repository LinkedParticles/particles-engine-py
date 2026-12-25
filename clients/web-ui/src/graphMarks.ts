/*
 * Pure geometry for the graph render (graphRender.ts): which particles share
 * one drawn edge, and which subject labels fit on screen without overlapping.
 *
 * Structure and pixels only. Every epistemic value used here arrives
 * server-computed in the GraphData payload; a bundle picks its best-supported
 * member and shows that member's value, it never combines values.
 *
 * No DOM and no Cytoscape, so test/graph/check.mjs can run it under Node.
 */

// ---------------------------------------------------------------------------
// Edge bundles: one drawn line per subject pair and line kind
// ---------------------------------------------------------------------------

/** What bundling reads of one particle (a subset of GraphParticleInfo). */
export interface EdgeParticle {
  status: string;
  effective_confidence: number;
  ghost?: boolean | null;
  retrieval_hit?: boolean | null;
  contested?: unknown;
}

export interface EdgeRef {
  particle_id: string;
  source: string;
  target: string;
}

export type EdgeKind = "CURRENT" | "SUPERSEDED" | "PROVENANCE_STALE" | "RETRACTED";

export function edgeKind(status: string): EdgeKind {
  if (status === "SUPERSEDED" || status === "PROVENANCE_STALE" || status === "RETRACTED") {
    return status;
  }
  return "CURRENT";
}

/** Line style per kind: the status encoding. */
export function edgeLineStyle(kind: EdgeKind): string {
  if (kind === "PROVENANCE_STALE") return "dotted";
  return kind === "CURRENT" ? "solid" : "dashed";
}

export interface EdgeBundle {
  source: string;
  target: string;
  kind: EdgeKind;
  /** Every member is a history ghost (bundles never mix ghosts and current). */
  ghost: boolean;
  /** Every member is a retrieval hit (hits never share a line with the rest). */
  hit: boolean;
  /** Members, best-supported first (effective confidence, then id). */
  particleIds: string[];
  /** Some member is contested. */
  contested: boolean;
}

/**
 * Group the render's edges so that each subject pair draws one line per
 * (line kind, ghost or current, retrieval hit or not) instead of one line
 * per particle. A real
 * store holds pairs joined by dozens of particles, and drawing each as its
 * own curve turns the pair into an unreadable band.
 *
 * Kinds and retrieval hits stay separate so the legend holds for every
 * drawn line, and ghosts so the history toggle hides exactly the ghosts.
 * Order is first appearance in `edges` (the server sorts them), so the same
 * payload always yields the same bundles.
 */
export function bundleEdges(
  edges: ReadonlyArray<EdgeRef>,
  particles: Readonly<Record<string, EdgeParticle>>,
): EdgeBundle[] {
  const byKey = new Map<string, EdgeBundle>();
  for (const e of edges) {
    const info = particles[e.particle_id];
    if (!info) continue;
    const [a, b] = e.source <= e.target ? [e.source, e.target] : [e.target, e.source];
    const kind = edgeKind(info.status);
    const ghost = Boolean(info.ghost);
    const hit = Boolean(info.retrieval_hit);
    const key = JSON.stringify([a, b, kind, ghost, hit]);
    let bundle = byKey.get(key);
    if (!bundle) {
      bundle = { source: a, target: b, kind, ghost, particleIds: [], hit, contested: false };
      byKey.set(key, bundle);
    }
    if (bundle.particleIds.indexOf(e.particle_id) !== -1) continue;
    bundle.particleIds.push(e.particle_id);
    if (info.contested) bundle.contested = true;
  }
  const out = [...byKey.values()];
  for (const bundle of out) {
    bundle.particleIds.sort((x, y) => {
      const d = particles[y].effective_confidence - particles[x].effective_confidence;
      return d !== 0 ? d : x < y ? -1 : x > y ? 1 : 0;
    });
  }
  return out;
}

/** Line width for a bundle of `count` particles: log-scaled and capped. */
export function bundleWidth(count: number): number {
  const n = Math.max(1, count);
  return Math.round(Math.min(10, 2 + 1.6 * Math.log2(n)) * 10) / 10;
}

// ---------------------------------------------------------------------------
// Label metrics: text that stays readable when the fit zooms far out
// ---------------------------------------------------------------------------

export const BASE_FONT = 11;
const BASE_WRAP = 130;
const BASE_MARGIN = 4;
/** Smallest wrap width and label offset on screen, in CSS px. */
const MIN_WRAP_PX = 80;
const MIN_MARGIN_PX = 3;
/** Past this zoom-out the label text stops growing in canvas units. */
const MIN_ZOOM = 0.005;

export interface LabelMetrics {
  /** All three in canvas units (Cytoscape multiplies them by the zoom). */
  font: number;
  wrap: number;
  margin: number;
}

/**
 * Label font, wrap width and offset for a zoom level. Font size is in canvas
 * units, so a fit that zooms out shrinks it; this counter-scales it to stay
 * BASE_FONT CSS px on screen at any zoom at or below 1 and to grow with the
 * zoom above 1. The wrap width and the offset get a floor in screen px the
 * same way: fixed in canvas units, a far zoom-out would leave the wrap width
 * a few screen pixels wide and put every word on its own line.
 */
export function labelMetrics(zoom: number): LabelMetrics {
  const z = Math.max(MIN_ZOOM, Math.min(1, zoom));
  const font = Math.round(BASE_FONT / z);
  return {
    font,
    wrap: Math.max(BASE_WRAP, Math.round((font * MIN_WRAP_PX) / BASE_FONT)),
    margin: Math.max(BASE_MARGIN, Math.round((font * MIN_MARGIN_PX) / BASE_FONT)),
  };
}

// ---------------------------------------------------------------------------
// Fit: the nodes fill the canvas less a margin for the labels around them
// ---------------------------------------------------------------------------

/** Label margin at the left and right of the canvas: a share of its width, bounded. */
const SIDE_MARGIN_SHARE = 0.22;
const SIDE_MARGIN_MIN = 40;
const SIDE_MARGIN_MAX = 150;
/** Label margin above and below: about two lines of label text. */
const END_MARGIN = 36;
/** A render of one or two nodes is not blown up to fill the canvas. */
const MAX_FIT_ZOOM = 2;

/**
 * The zoom and pan that centre the box `b` (the nodes' extent, in canvas
 * units, labels excluded) in a `width` by `height` px canvas with room left
 * around it for labels. Null when the canvas has no size or `b` is empty.
 */
export function canvasFit(
  b: { x1: number; y1: number; x2: number; y2: number },
  width: number,
  height: number,
): { zoom: number; pan: { x: number; y: number } } | null {
  if (!(width > 0 && height > 0) || !(b.x2 >= b.x1 && b.y2 >= b.y1)) return null;
  const side = Math.max(SIDE_MARGIN_MIN, Math.min(SIDE_MARGIN_MAX, width * SIDE_MARGIN_SHARE));
  const roomX = Math.max(width * 0.2, width - 2 * side);
  const roomY = Math.max(height * 0.2, height - 2 * END_MARGIN);
  const zoom = Math.min(
    MAX_FIT_ZOOM,
    roomX / Math.max(1, b.x2 - b.x1),
    roomY / Math.max(1, b.y2 - b.y1),
  );
  return {
    zoom,
    pan: {
      x: width / 2 - (zoom * (b.x1 + b.x2)) / 2,
      y: height / 2 - (zoom * (b.y1 + b.y2)) / 2,
    },
  };
}

// ---------------------------------------------------------------------------
// Label placement: the highest-priority labels that do not overlap
// ---------------------------------------------------------------------------

/**
 * Size of a label wrapped the way Cytoscape wraps it: greedy, on whitespace,
 * with a word wider than the limit left whole on its own line. `wordWidths`
 * and `spaceWidth` are measured at a 1px font and multiplied by `scale`.
 */
export function wrappedSize(
  wordWidths: ReadonlyArray<number>,
  spaceWidth: number,
  scale: number,
  maxWidth: number,
  lineHeight: number,
): { w: number; h: number } {
  let lines = 0;
  let widest = 0;
  let line = 0;
  for (const unit of wordWidths) {
    const word = unit * scale;
    if (line > 0 && line + spaceWidth * scale + word > maxWidth) {
      widest = Math.max(widest, line);
      lines += 1;
      line = word;
    } else {
      line = line > 0 ? line + spaceWidth * scale + word : word;
    }
  }
  if (line > 0) {
    widest = Math.max(widest, line);
    lines += 1;
  }
  return { w: widest, h: lines * lineHeight };
}

/** Which side of its node a label sits on: [-1 left | 0 | 1 right, -1 above | 0 | 1 below]. */
export type LabelSide = [number, number];

/**
 * The side facing away from the layout's centre, for a node at (dx, dy) from
 * it (screen axes, y down). Eight sectors: a node right of the centre gets
 * its label on the right, one below right gets it below right, and so on, so
 * the labels of a ring sit outside it. A node at the centre gets it below.
 */
export function outwardSide(dx: number, dy: number): LabelSide {
  const r = Math.hypot(dx, dy);
  if (r < 1e-6) return [0, 1];
  const c = dx / r;
  const s = dy / r;
  return [c > 0.5 ? 1 : c < -0.5 ? -1 : 0, s > 0.5 ? 1 : s < -0.5 ? -1 : 0];
}

/**
 * The box of a `w` by `h` label on `side` of a node centred at (cx, cy),
 * where `reach` is the node's half-size plus the label offset. Mirrors how
 * Cytoscape anchors a label for text-halign and text-valign.
 */
export function labelBox(
  cx: number,
  cy: number,
  reach: number,
  w: number,
  h: number,
  side: LabelSide,
): { x: number; y: number; w: number; h: number } {
  const x = side[0] > 0 ? cx + reach : side[0] < 0 ? cx - reach - w : cx - w / 2;
  const y = side[1] > 0 ? cy + reach : side[1] < 0 ? cy - reach - h : cy - h / 2;
  return { x, y, w, h };
}

export interface LabelCandidate {
  id: string;
  /** Higher wins a contested spot. */
  priority: number;
  /** The label's box in screen px: left, top, width, height. */
  x: number;
  y: number;
  w: number;
  h: number;
}

/** A box in screen px: left, top, width, height. */
export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

/**
 * The labels to draw: walk the candidates from highest priority down (id
 * breaks ties, so the result is a pure function of the input) and keep each
 * one whose box clears every box already kept by `pad` px. `occupied` boxes
 * are taken from the start, for a second pass over what a first one left.
 */
export function pickLabels(
  cands: ReadonlyArray<LabelCandidate>,
  pad = 2,
  occupied: ReadonlyArray<Box> = [],
): Set<string> {
  const order = [...cands].sort((p, q) =>
    q.priority !== p.priority ? q.priority - p.priority : p.id < q.id ? -1 : p.id > q.id ? 1 : 0,
  );
  const kept: Box[] = [...occupied];
  const ids = new Set<string>();
  for (const c of order) {
    if (c.w <= 0 || c.h <= 0) continue;
    let clear = true;
    for (const k of kept) {
      if (
        c.x < k.x + k.w + pad &&
        k.x < c.x + c.w + pad &&
        c.y < k.y + k.h + pad &&
        k.y < c.y + c.h + pad
      ) {
        clear = false;
        break;
      }
    }
    if (clear) {
      kept.push(c);
      ids.add(c.id);
    }
  }
  return ids;
}

/** A label with the boxes it could take, most preferred first. */
export interface LabelOption {
  id: string;
  priority: number;
  boxes: ReadonlyArray<Box>;
}

/**
 * Like pickLabels, for labels that may sit on more than one side of their
 * node: each label, from highest priority down, takes the first of its boxes
 * that clears everything already taken. Returns the index of the box each
 * placed label took.
 */
export function placeLabelBoxes(
  cands: ReadonlyArray<LabelOption>,
  pad = 2,
  occupied: ReadonlyArray<Box> = [],
): Map<string, number> {
  const order = [...cands].sort((p, q) =>
    q.priority !== p.priority ? q.priority - p.priority : p.id < q.id ? -1 : p.id > q.id ? 1 : 0,
  );
  const taken: Box[] = [...occupied];
  const placed = new Map<string, number>();
  for (const c of order) {
    for (let i = 0; i < c.boxes.length; i += 1) {
      const b = c.boxes[i];
      if (b.w <= 0 || b.h <= 0) continue;
      let clear = true;
      for (const k of taken) {
        if (
          b.x < k.x + k.w + pad &&
          k.x < b.x + b.w + pad &&
          b.y < k.y + k.h + pad &&
          k.y < b.y + b.h + pad
        ) {
          clear = false;
          break;
        }
      }
      if (clear) {
        taken.push(b);
        placed.set(c.id, i);
        break;
      }
    }
  }
  return placed;
}

const COMPASS: ReadonlyArray<LabelSide> = [
  [1, 0],
  [1, 1],
  [0, 1],
  [-1, 1],
  [-1, 0],
  [-1, -1],
  [0, -1],
  [1, -1],
];

/**
 * The eight sides a label can take, starting from `first` and working round
 * to the opposite side: the next side clockwise, the next anticlockwise, and
 * so on. A label that cannot sit on its preferred side takes the nearest one
 * that is free.
 */
export function sideOrder(first: LabelSide): LabelSide[] {
  const at = COMPASS.findIndex((s) => s[0] === first[0] && s[1] === first[1]);
  const start = at === -1 ? 2 : at;
  const out: LabelSide[] = [COMPASS[start]];
  for (let step = 1; step <= 4; step += 1) {
    out.push(COMPASS[(start + step) % 8]);
    if (step < 4) out.push(COMPASS[(start + 8 - step) % 8]);
  }
  return out;
}

/** Label priority: the anchor, then contested subjects, then by mass. */
export function labelPriority(hop: number, contested: boolean, mass: number): number {
  const tier = hop === 0 ? 2 : contested ? 1 : 0;
  return tier * 1e6 + Math.min(mass, 999999);
}

// ---------------------------------------------------------------------------
// Ring positions: groups as arcs, a crowded hop on several tracks
// ---------------------------------------------------------------------------

/** One subject node, in the order the engine lists it (the ring order). */
export interface RingNode {
  id: string;
  hop: number;
  /** The engine's group number, or null for the anchor and the ungrouped. */
  cluster: number | null;
}

/** Arc a subject gets along its track, in canvas units. */
const SLOT_PITCH = 64;
/** Distance between two tracks of one hop, in canvas units. */
const TRACK_GAP = 96;
/** A hop is put on more tracks while its subjects would get less arc than this on screen. */
export const MIN_ARC_PX = 18;
export const MAX_TRACKS = 5;
/** The innermost track of a hop is no nearer the centre than this share of its outermost. */
const INNER_SHARE = 0.4;
/**
 * How near the centre the first track may come when no anchor sits there:
 * a part opened without its anchor has the middle to itself.
 */
const ANCHORLESS_CLEARANCE = SLOT_PITCH;
/** The same share when no anchor sits at the centre: the tracks may use the middle. */
const ANCHORLESS_INNER_SHARE = 0.25;

/** The radius in CSS px the fit gives the outermost ring of a width by height canvas. */
export function fitRadiusPx(width: number, height: number): number {
  const side = Math.max(SIDE_MARGIN_MIN, Math.min(SIDE_MARGIN_MAX, width * SIDE_MARGIN_SHARE));
  const roomX = Math.max(width * 0.2, width - 2 * side);
  const roomY = Math.max(height * 0.2, height - 2 * END_MARGIN);
  return Math.min(roomX, roomY) / 2;
}

interface HopBlock {
  /** Members in list order; a group's heaviest-linked subject comes first. */
  members: string[];
  /** Positions the block takes on the ring: its members, plus one left empty after a group. */
  slots: number;
}

/**
 * A hop's nodes as blocks: each group in list order, then the ungrouped. A
 * group is followed by `gap` empty positions, one for every track, so that
 * the break between two groups is as wide as a subject on each of them.
 */
function hopBlocks(nodes: ReadonlyArray<RingNode>, gap: number, fitGap = false): HopBlock[] {
  const blocks: HopBlock[] = [];
  const byCluster = new Map<number, HopBlock>();
  const loose: string[] = [];
  for (const n of nodes) {
    if (n.cluster === null) {
      loose.push(n.id);
      continue;
    }
    let block = byCluster.get(n.cluster);
    if (!block) {
      block = { members: [], slots: 0 };
      byCluster.set(n.cluster, block);
      blocks.push(block);
    }
    block.members.push(n.id);
  }
  for (const block of blocks) {
    // `fitGap` gives a small group a gap of half its own size, rounded up: it
    // sits on few tracks, and that is the break it needs to stand apart. A
    // part made of dozens of pairs would otherwise be mostly gaps.
    const own = fitGap ? Math.min(gap, Math.ceil(block.members.length / 2)) : gap;
    block.slots = block.members.length + own;
  }
  if (loose.length) blocks.push({ members: loose, slots: loose.length });
  return blocks;
}

/** Track radii for a hop of `slots` positions on at most `tracks` tracks, outside `clearance`. */
function trackRadii(
  slots: number,
  tracks: number,
  clearance: number,
  innerShare = INNER_SHARE,
): number[] {
  const needed = (slots * SLOT_PITCH) / (2 * Math.PI);
  for (let k = tracks; k >= 1; k -= 1) {
    // k tracks TRACK_GAP apart whose circumferences add up to the arc needed.
    const inner = (needed - (TRACK_GAP * k * (k - 1)) / 2) / k;
    const floor = Math.max(clearance, (innerShare / (1 - innerShare)) * (k - 1) * TRACK_GAP);
    if (inner >= floor || k === 1) {
      const r0 = Math.max(inner, floor);
      return Array.from({ length: k }, (_, i) => r0 + i * TRACK_GAP);
    }
  }
  return [clearance];
}

/** Largest-remainder split of `count` members over tracks in proportion to `radii`. */
function splitByRadius(count: number, radii: ReadonlyArray<number>): number[] {
  const total = radii.reduce((a, b) => a + b, 0);
  const exact = radii.map((r) => (count * r) / total);
  const out = exact.map(Math.floor);
  let left = count - out.reduce((a, b) => a + b, 0);
  const order = exact
    .map((x, i) => [x - Math.floor(x), i] as const)
    .sort((p, q) => q[0] - p[0] || q[1] - p[1]);
  for (const [, i] of order) {
    if (left <= 0) break;
    out[i] += 1;
    left -= 1;
  }
  return out;
}

function placeRings(
  nodes: ReadonlyArray<RingNode>,
  tracks: number,
  anchorless: boolean,
): { positions: Record<string, { x: number; y: number }>; outer: number; trackCount: number } {
  const positions: Record<string, { x: number; y: number }> = {};
  const hops = [...new Set(nodes.map((n) => n.hop))].sort((a, b) => a - b);
  let outer = 0;
  let trackCount = 0;
  for (const hop of hops) {
    const here = nodes.filter((n) => n.hop === hop);
    if (hop === 0) {
      // The anchor sits at the centre; a scope with several hop-0 subjects
      // (no single anchor) spreads them on one small ring.
      if (here.length === 1) {
        positions[here[0].id] = { x: 0, y: 0 };
      } else {
        const r = Math.max(TRACK_GAP, (here.length * SLOT_PITCH) / (2 * Math.PI));
        here.forEach((n, i) => {
          const a = -Math.PI / 2 + (2 * Math.PI * i) / here.length;
          positions[n.id] = { x: r * Math.cos(a), y: r * Math.sin(a) };
        });
        outer = r;
      }
      continue;
    }
    // A hop keeps clear of the anchor, and of the hop inside it by twice the
    // track gap, so that a hop still reads as one band.
    // With no anchor drawn (and no hop inside this one) there is nothing at
    // the centre to keep clear of.
    const clearance =
      outer === 0 && anchorless
        ? ANCHORLESS_CLEARANCE
        : outer + (outer === 0 ? 1.5 : 2) * TRACK_GAP;
    // The gap after a group is one position per track, and the track count
    // depends on the positions needed: settle it in two steps.
    const first = hopBlocks(here, 1, anchorless);
    const innerShare = anchorless ? ANCHORLESS_INNER_SHARE : INNER_SHARE;
    const tracksUsed = trackRadii(
      first.reduce((a, b) => a + b.slots, 0),
      tracks,
      clearance,
      innerShare,
    ).length;
    const blocks = hopBlocks(here, tracksUsed, anchorless);
    const slots = blocks.reduce((a, b) => a + b.slots, 0);
    const radii = trackRadii(slots, tracksUsed, clearance, innerShare);
    trackCount = Math.max(trackCount, radii.length);
    let start = -Math.PI / 2;
    for (const block of blocks) {
      const span = (2 * Math.PI * block.slots) / slots;
      const usable = (span * block.members.length) / block.slots;
      const counts = splitByRadius(block.members.length, radii);
      let next = 0;
      counts.forEach((count, track) => {
        for (let j = 0; j < count; j += 1) {
          const a = start + (usable * (j + 0.5)) / count;
          const r = radii[track];
          positions[block.members[next]] = { x: r * Math.cos(a), y: r * Math.sin(a) };
          next += 1;
        }
      });
      start += span;
    }
    outer = radii[radii.length - 1];
  }
  return { positions, outer, trackCount };
}

/**
 * Where each subject of a ring layout sits, in canvas units round the anchor.
 *
 * A hop is a band round the anchor. Its subjects are placed in list order, so
 * each of the engine's groups takes one sector of the band with one empty
 * position after it on every track, and the ungrouped subjects take the last
 * sector. One
 * track is used while each subject gets at least MIN_ARC_PX of arc on a
 * `width` by `height` canvas; a crowded hop is put on the fewest tracks that
 * give it that, at most MAX_TRACKS, a group keeping its sector across them
 * with its first-listed subjects nearest the anchor. A pure function of the
 * list and the canvas size.
 *
 * `anchorless` places a list that holds no anchor, a part opened without
 * it. The groups keep their sectors. The tracks may come
 * nearer the centre, which nothing holds, and a small group takes a gap of
 * half its own size, so that a part made of dozens of pairs still gives each
 * subject its arc.
 */
export function ringPositions(
  nodes: ReadonlyArray<RingNode>,
  width: number,
  height: number,
  anchorless = false,
): { positions: Record<string, { x: number; y: number }>; tracks: number; arcPx: number } {
  const radiusPx = fitRadiusPx(width, height);
  let placed = placeRings(nodes, 1, anchorless);
  let arcPx = placed.outer > 0 ? (SLOT_PITCH * radiusPx) / placed.outer : Infinity;
  for (let k = 2; k <= MAX_TRACKS && arcPx < MIN_ARC_PX; k += 1) {
    const next = placeRings(nodes, k, anchorless);
    if (next.trackCount < k) break; // no hop is crowded enough to use another track
    placed = next;
    arcPx = (SLOT_PITCH * radiusPx) / placed.outer;
  }
  return { positions: placed.positions, tracks: Math.max(1, placed.trackCount), arcPx };
}

// ---------------------------------------------------------------------------
// An opened part: listed or drawn
// ---------------------------------------------------------------------------

/** As much of a render as the list-or-picture rule reads. */
export interface OpenedPartLike {
  scope_ref: string;
  groups?: ReadonlyArray<{
    kind: string;
    members?: ReadonlyArray<{ unread?: boolean | null }> | null;
  }> | null;
  links?: ReadonlyArray<{ source: string; target: string }> | null;
  notices?: ReadonlyArray<{ knob?: string | null }> | null;
}

/** The knob of the read limit and of the member list's bound, which is the same number. */
export const READ_LIMIT_KNOB = "graph.max_overview_subjects";

/**
 * Whether an opened part is listed and not drawn: the part whose subjects
 * share particles with the anchor and with no other neighbour, so that no
 * line joins any two of them.
 *
 * A part of that kind that holds a subject past the read limit is drawn:
 * those subjects' links were not read when the neighbourhood was divided,
 * so lines can join them, and an opened render carries those lines. So is
 * one whose render carries a line between two of its subjects, whatever the
 * member list says, and so is one whose render carries a notice of the read
 * limit: the neighbourhood is past it, or the member list was cut at it, and
 * either way the members in hand are not all of them.
 */
export function listedNotDrawn(data: OpenedPartLike): boolean {
  const group = (data.groups ?? [])[0];
  if (!group || group.kind !== "ungrouped") return false;
  if ((group.members ?? []).some((m) => m.unread)) return false;
  if ((data.notices ?? []).some((n) => n.knob === READ_LIMIT_KNOB)) return false;
  const anchor = data.scope_ref;
  return !(data.links ?? []).some((l) => l.source !== anchor && l.target !== anchor);
}

// ---------------------------------------------------------------------------
// Notices: which take the line above the picture, and in what order
// ---------------------------------------------------------------------------

/** One classified disclosure line, as `GraphData.notices` carries it. */
export interface NoticeLike {
  kind?: string | null;
  where?: string | null;
  text: string;
  short?: string | null;
  knob?: string | null;
}

/** A notice with its vocabulary read: an unknown value is shown, never dropped. */
export interface ReadNotice {
  kind: "scope" | "limit" | "note";
  where: "view" | "panel";
  text: string;
  /** What the one-line form says: the short form, or the sentence when there is none. */
  short: string;
  knob: string | null;
}

/** The knob of the cut that makes a picture a lower bound. It is never folded away. */
export const NODE_CUT_KNOB = "graph.max_nodes";

function readNotice(n: NoticeLike): ReadNotice {
  const kind = n.kind === "scope" || n.kind === "note" ? n.kind : "limit";
  const where = n.where === "panel" ? "panel" : "view";
  return { kind, where, text: n.text, short: n.short || n.text, knob: n.knob ?? null };
}

/**
 * What a page says about a render's notices.
 *
 * `line` is what the one line above the picture holds, in order: the limits
 * on the view, the node cut before any other, then the notes. A scope notice
 * is never in it (the header states scope), nor a limit on a panel's list
 * (the panel states it). `full` is every notice but the scope ones, in the
 * engine's order, for the reader who opens the line. A notice whose kind or
 * place this client does not know reads as a limit on the view, so it shows.
 */
export function noticeLine(notices: ReadonlyArray<NoticeLike>): {
  line: ReadNotice[];
  full: ReadNotice[];
} {
  const read = notices.map(readNotice);
  const limits = read.filter((n) => n.kind === "limit" && n.where === "view");
  const cut = limits.filter((n) => n.knob === NODE_CUT_KNOB);
  const rest = limits.filter((n) => n.knob !== NODE_CUT_KNOB);
  const notes = read.filter((n) => n.kind === "note" && n.where === "view");
  return { line: [...cut, ...rest, ...notes], full: read.filter((n) => n.kind !== "scope") };
}

/**
 * How many entries of the notice line fit in `room` px, given each entry's
 * width, the gap between two and the width of the closing "and N more".
 * The first entry always shows: it is the node cut when there is one.
 */
export function noticesThatFit(
  widths: ReadonlyArray<number>,
  gap: number,
  room: number,
  moreWidth: number,
): number {
  if (widths.length === 0) return 0;
  const total = widths.reduce((a, b) => a + b, 0) + gap * (widths.length - 1);
  if (total <= room) return widths.length;
  let used = widths[0];
  let kept = 1;
  for (let i = 1; i < widths.length; i += 1) {
    if (used + gap + widths[i] + gap + moreWidth > room) break;
    used += gap + widths[i];
    kept += 1;
  }
  return kept;
}

// ---------------------------------------------------------------------------
// The neighbourhood overview: where its parts sit
// ---------------------------------------------------------------------------

/** Where one mark of an overview sits and how large it is, in canvas px from the centre. */
export interface OverviewMark {
  x: number;
  y: number;
  r: number;
  /** Which way its caption runs: away from the anchor. */
  side: "left" | "right";
}

export interface OverviewLayout {
  anchor: { x: number; y: number; r: number };
  /** One mark per part, in the order the parts were given. */
  parts: OverviewMark[];
  /** The room each caption has, in px. */
  captionWidth: number;
  /** The height each part has to itself, mark and caption, in px. */
  band: number;
}

/** Radius of the anchor's mark. */
export const OVERVIEW_ANCHOR_R = 14;
/** The smallest a part's mark is drawn, so a part of one subject can be seen and opened. */
export const OVERVIEW_MIN_R = 8;
/** The largest a part's mark is drawn. */
export const OVERVIEW_MAX_R = 40;
/** Clear space kept between two marks. */
const OVERVIEW_GAP = 6;

/**
 * Place the parts of a neighbourhood overview round its anchor.
 *
 * The anchor sits at the centre. The parts are placed in list order clockwise
 * from the top: the first half down an arc on the right, the rest up an arc on
 * the left, evenly spaced by height so each caption has a band of its own
 * beside its mark. A part's area follows its count: its radius is the largest
 * radius times the square root of its share of the largest count, never
 * below OVERVIEW_MIN_R. The largest radius is what the vertical spacing
 * leaves, so two marks never touch. A pure function of the counts and the
 * canvas size.
 */
export function overviewLayout(
  counts: ReadonlyArray<number>,
  width: number,
  height: number,
): OverviewLayout {
  const anchor = { x: 0, y: 0, r: OVERVIEW_ANCHOR_R };
  const n = counts.length;
  const captionWidth = Math.max(90, Math.min(190, width * 0.2));
  if (n === 0) return { anchor, parts: [], captionWidth, band: height };

  const right = Math.ceil(n / 2);
  const left = n - right;
  const ry = Math.max(40, height / 2 - 26);
  const band = (2 * ry) / Math.max(right, left, 1);
  const largest = Math.max(OVERVIEW_MIN_R, Math.min(OVERVIEW_MAX_R, band / 2 - OVERVIEW_GAP / 2));
  const rx = Math.max(60, width / 2 - captionWidth - largest - 10);
  const most = Math.max(1, ...counts);

  const parts: OverviewMark[] = counts.map((count, i) => {
    const onRight = i < right;
    const slots = onRight ? right : left;
    // Down the right arc, then up the left one: clockwise from the top.
    const slot = onRight ? i : left - 1 - (i - right);
    const y = -ry + ((slot + 0.5) * 2 * ry) / slots;
    const reach = rx * Math.sqrt(Math.max(0, 1 - (y / ry) ** 2));
    // An arc's ends curve in towards the centre line: keep each mark clear of
    // the anchor and of the mark opposite it.
    const x = Math.max(reach, largest + OVERVIEW_ANCHOR_R + OVERVIEW_GAP);
    const r = Math.max(OVERVIEW_MIN_R, largest * Math.sqrt(Math.max(0, count) / most));
    return { x: onRight ? x : -x, y, r, side: onRight ? "right" : "left" };
  });
  return { anchor, parts, captionWidth, band };
}

/**
 * Line width for `count` particles between a part and the anchor, or between
 * two parts: log-scaled and capped, on a wider range than `bundleWidth`, since
 * a part stands for many subjects.
 */
export function overviewLineWidth(count: number): number {
  const n = Math.max(1, count);
  return Math.round(Math.min(10, 1 + 1.1 * Math.log2(n)) * 10) / 10;
}

/**
 * Break a caption into at most `maxLines` lines of at most `maxChars`
 * characters, at spaces, ending the last line with an ellipsis when text is
 * left over. A word longer than a line is cut. Pure.
 */
export function wrapCaption(text: string, maxChars: number, maxLines: number): string[] {
  const room = Math.max(4, Math.floor(maxChars));
  const words = text
    .split(/\s+/)
    .filter(Boolean)
    .map((w) => (w.length <= room ? w : `${w.slice(0, room - 1)}…`));
  const lines: string[] = [];
  let i = 0;
  while (i < words.length && lines.length < maxLines) {
    let line = words[i];
    i += 1;
    while (i < words.length && line.length + 1 + words[i].length <= room) {
      line += ` ${words[i]}`;
      i += 1;
    }
    lines.push(line);
  }
  if (i < words.length && lines.length) {
    const last = lines[lines.length - 1].replace(/[,…]+$/, "");
    lines[lines.length - 1] = `${last.length > room - 1 ? last.slice(0, room - 1) : last}…`;
  }
  return lines;
}

/** One drawn line of a part's label: its written title, or its caption. */
export interface OverviewLabelLine {
  text: string;
  kind: "title" | "caption";
}

/**
 * The lines a part's label draws in `room` lines: the written
 * title first when the part has one, then its caption. With three lines or
 * more a title takes up to two and the caption the rest; with two, one each;
 * with one, the title alone, and the caption stays in the tooltip and the
 * panel. A part with no title draws its caption as before. Pure.
 */
export function overviewLabelLines(
  title: string | null,
  caption: string,
  maxChars: number,
  room: number,
): OverviewLabelLine[] {
  const lines = Math.max(1, Math.floor(room));
  if (!title) {
    return wrapCaption(caption, maxChars, lines).map((text) => ({ text, kind: "caption" }));
  }
  const titled = wrapCaption(title, maxChars, lines >= 3 ? 2 : 1);
  const left = lines - titled.length;
  const captioned = left > 0 ? wrapCaption(caption, maxChars, left) : [];
  return [
    ...titled.map((text): OverviewLabelLine => ({ text, kind: "title" })),
    ...captioned.map((text): OverviewLabelLine => ({ text, kind: "caption" })),
  ];
}
