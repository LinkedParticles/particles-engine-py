/*
 * Checks for the graph render's pure geometry (src/graphMarks.ts): edge
 * bundling, label metrics and label placement, and for the scope picker's
 * particle-id reading (src/particleView.ts). No DOM and no Cytoscape.
 *
 *   node test/graph/check.mjs
 */
import assert from "node:assert/strict";
import esbuild from "esbuild";
import { mkdtempSync } from "fs";
import { tmpdir } from "os";
import { dirname, join, resolve } from "path";
import { fileURLToPath, pathToFileURL } from "url";

const WEB = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const out = join(mkdtempSync(join(tmpdir(), "graph-marks-")), "marks.mjs");
await esbuild.build({
  entryPoints: [join(WEB, "src/graphMarks.ts")],
  bundle: true,
  format: "esm",
  platform: "node",
  outfile: out,
  logLevel: "silent",
});
const {
  BASE_FONT,
  MIN_ARC_PX,
  OVERVIEW_ANCHOR_R,
  OVERVIEW_MIN_R,
  bundleEdges,
  bundleWidth,
  canvasFit,
  edgeKind,
  edgeLineStyle,
  fitRadiusPx,
  labelBox,
  labelMetrics,
  labelPriority,
  listedNotDrawn,
  noticeLine,
  noticesThatFit,
  outwardSide,
  overviewLayout,
  overviewLabelLines,
  pickLabels,
  placeLabelBoxes,
  ringPositions,
  sideOrder,
  wrapCaption,
  wrappedSize,
} = await import(pathToFileURL(out).href);

let passed = 0;
function check(name, fn) {
  fn();
  passed += 1;
}

const particle = (over = {}) => ({ status: "ACTIVE", effective_confidence: 0.5, ...over });

// --- edge bundling -----------------------------------------------------------

check("one line per pair, best-supported member first", () => {
  const P = {
    p1: particle({ effective_confidence: 0.4 }),
    p2: particle({ effective_confidence: 0.9 }),
    p3: particle({ effective_confidence: 0.9 }),
  };
  const bundles = bundleEdges(
    [
      { particle_id: "p1", source: "a", target: "b" },
      { particle_id: "p3", source: "b", target: "a" },
      { particle_id: "p2", source: "a", target: "b" },
      { particle_id: "p1", source: "a", target: "c" },
    ],
    P,
  );
  assert.equal(bundles.length, 2);
  assert.deepEqual(bundles[0], {
    source: "a",
    target: "b",
    kind: "CURRENT",
    ghost: false,
    hit: false,
    particleIds: ["p2", "p3", "p1"],
    contested: false,
  });
  assert.deepEqual(bundles[1].particleIds, ["p1"]);
});

check("line kinds and ghosts keep their own lines", () => {
  const P = {
    live: particle(),
    stale: particle({ status: "PROVENANCE_STALE" }),
    old: particle({ status: "SUPERSEDED", ghost: true }),
    older: particle({ status: "SUPERSEDED", ghost: true }),
    gone: particle({ status: "RETRACTED", ghost: true }),
  };
  const edges = Object.keys(P).map((particle_id) => ({ particle_id, source: "a", target: "b" }));
  const bundles = bundleEdges(edges, P);
  assert.deepEqual(
    bundles.map((b) => [b.kind, b.ghost, b.particleIds.length]),
    [
      ["CURRENT", false, 1],
      ["PROVENANCE_STALE", false, 1],
      ["SUPERSEDED", true, 2],
      ["RETRACTED", true, 1],
    ],
  );
});

check("retrieval hits draw their own line; one contested member marks its line", () => {
  const P = {
    p1: particle(),
    p2: particle({ retrieval_hit: true }),
    p3: particle({ contested: { bases: ["x"] } }),
  };
  const bundles = bundleEdges(
    Object.keys(P).map((particle_id) => ({ particle_id, source: "a", target: "b" })),
    P,
  );
  assert.deepEqual(
    bundles.map((b) => [b.hit, b.contested, b.particleIds]),
    [
      [false, true, ["p1", "p3"]],
      [true, false, ["p2"]],
    ],
  );
});

check("an edge whose particle is not in the payload is dropped", () => {
  assert.deepEqual(bundleEdges([{ particle_id: "nope", source: "a", target: "b" }], {}), []);
});

check("a particle listed twice on one pair counts once", () => {
  const [b] = bundleEdges(
    [
      { particle_id: "p1", source: "a", target: "b" },
      { particle_id: "p1", source: "a", target: "b" },
    ],
    { p1: particle() },
  );
  assert.deepEqual(b.particleIds, ["p1"]);
});

check("width grows with the count and is capped", () => {
  assert.equal(bundleWidth(1), 2);
  assert.ok(bundleWidth(2) > bundleWidth(1));
  assert.ok(bundleWidth(8) > bundleWidth(2));
  assert.equal(bundleWidth(169), 10);
  assert.equal(bundleWidth(0), 2);
});

check("status maps to the legend's line styles", () => {
  assert.equal(edgeLineStyle(edgeKind("ACTIVE")), "solid");
  assert.equal(edgeLineStyle(edgeKind("INCONSISTENCY")), "solid");
  assert.equal(edgeLineStyle(edgeKind("SUPERSEDED")), "dashed");
  assert.equal(edgeLineStyle(edgeKind("RETRACTED")), "dashed");
  assert.equal(edgeLineStyle(edgeKind("PROVENANCE_STALE")), "dotted");
});

// --- label metrics -----------------------------------------------------------

check("text stays BASE_FONT px on screen however far the fit zooms out", () => {
  for (const zoom of [1, 0.5, 0.17, 0.045, 0.01]) {
    const m = labelMetrics(zoom);
    assert.ok(Math.abs(m.font * zoom - BASE_FONT) < 1, `zoom ${zoom}: ${m.font * zoom}px`);
  }
  assert.equal(labelMetrics(3).font, BASE_FONT);
});

check("the wrap width and offset keep a floor on screen when zoomed far out", () => {
  const far = labelMetrics(0.045);
  assert.ok(far.wrap * 0.045 >= 78, `${far.wrap * 0.045}px`);
  assert.ok(far.margin * 0.045 >= 2.5);
  // At zoom 1 and above they are the fixed canvas-unit values.
  assert.deepEqual(labelMetrics(1), { font: 11, wrap: 130, margin: 4 });
  assert.deepEqual(labelMetrics(2), { font: 11, wrap: 130, margin: 4 });
});

check("a runaway zoom-out cannot produce an unbounded font", () => {
  assert.equal(labelMetrics(1e-9).font, labelMetrics(0.005).font);
});

check("a label faces away from the centre, in eight sectors", () => {
  assert.deepEqual(outwardSide(10, 0), [1, 0]);
  assert.deepEqual(outwardSide(-10, 0), [-1, 0]);
  assert.deepEqual(outwardSide(0, 10), [0, 1]);
  assert.deepEqual(outwardSide(0, -10), [0, -1]);
  assert.deepEqual(outwardSide(7, 7), [1, 1]);
  assert.deepEqual(outwardSide(-7, -7), [-1, -1]);
  // The centre itself (the anchor) keeps its label below.
  assert.deepEqual(outwardSide(0, 0), [0, 1]);
});

check("a label's box sits on its side of the node", () => {
  // A 40 by 10 label, 8px from the centre of a node at (100, 100).
  assert.deepEqual(labelBox(100, 100, 8, 40, 10, [0, 1]), { x: 80, y: 108, w: 40, h: 10 });
  assert.deepEqual(labelBox(100, 100, 8, 40, 10, [0, -1]), { x: 80, y: 82, w: 40, h: 10 });
  assert.deepEqual(labelBox(100, 100, 8, 40, 10, [1, 0]), { x: 108, y: 95, w: 40, h: 10 });
  assert.deepEqual(labelBox(100, 100, 8, 40, 10, [-1, 0]), { x: 52, y: 95, w: 40, h: 10 });
  assert.deepEqual(labelBox(100, 100, 8, 40, 10, [-1, -1]), { x: 52, y: 82, w: 40, h: 10 });
});

// --- fit ---------------------------------------------------------------------

check("the fit centres the nodes and leaves a label margin on every side", () => {
  // A 1000 by 1000 ring in a 1000 by 440 canvas: the height binds.
  const view = canvasFit({ x1: -500, y1: -500, x2: 500, y2: 500 }, 1000, 440);
  assert.equal(view.zoom, (440 - 72) / 1000);
  assert.deepEqual(view.pan, { x: 500, y: 220 });
  // A narrow canvas: the width binds, with a margin of 22% of it each side.
  const narrow = canvasFit({ x1: 0, y1: 0, x2: 1000, y2: 1000 }, 340, 420);
  assert.ok(Math.abs(narrow.zoom - (340 * 0.56) / 1000) < 1e-9);
  assert.ok(Math.abs(narrow.pan.x + narrow.zoom * 500 - 170) < 1e-9);
});

check("a tiny render is not blown up, and a sizeless canvas gives no fit", () => {
  assert.equal(canvasFit({ x1: 0, y1: 0, x2: 30, y2: 30 }, 1000, 440).zoom, 2);
  assert.equal(canvasFit({ x1: 0, y1: 0, x2: 30, y2: 30 }, 0, 0), null);
  assert.equal(
    canvasFit({ x1: Infinity, y1: Infinity, x2: -Infinity, y2: -Infinity }, 1000, 440),
    null,
  );
});

// --- label placement ---------------------------------------------------------

check("wrapping is greedy and leaves an over-long word whole", () => {
  // Words 30, 30 and 90 wide at this scale, a 5px space, a 70px limit.
  assert.deepEqual(wrappedSize([3, 3, 9], 0.5, 10, 70, 12), { w: 90, h: 24 });
  assert.deepEqual(wrappedSize([3, 3], 0.5, 10, 70, 12), { w: 65, h: 12 });
  assert.deepEqual(wrappedSize([], 0.5, 10, 70, 12), { w: 0, h: 0 });
});

check("overlapping labels yield to priority, and ties to the id", () => {
  const box = (id, priority, x) => ({ id, priority, x, y: 0, w: 50, h: 12 });
  const kept = pickLabels([box("low", 1, 0), box("high", 5, 30), box("far", 0, 200)]);
  assert.deepEqual([...kept].sort(), ["far", "high"]);
  assert.deepEqual([...pickLabels([box("b", 1, 0), box("a", 1, 10)])], ["a"]);
});

check("labels that clear each other by the pad all draw", () => {
  const cands = [0, 1, 2].map((i) => ({ id: `n${i}`, priority: i, x: i * 60, y: 0, w: 50, h: 12 }));
  assert.equal(pickLabels(cands).size, 3);
  // 1px apart is inside the default 2px pad.
  const tight = cands.map((c, i) => ({ ...c, x: i * 51 }));
  assert.deepEqual([...pickLabels(tight)].sort(), ["n0", "n2"]);
});

check("a second pass places only in the room the first one left", () => {
  const taken = [{ x: 0, y: 0, w: 50, h: 12 }];
  const kept = pickLabels(
    [
      { id: "under", priority: 9, x: 20, y: 4, w: 10, h: 12 },
      { id: "beside", priority: 1, x: 60, y: 0, w: 10, h: 12 },
    ],
    2,
    taken,
  );
  assert.deepEqual([...kept], ["beside"]);
});

check("a label takes the first of its sides that is free", () => {
  const blocked = [{ x: 0, y: 0, w: 50, h: 12 }];
  const placed = placeLabelBoxes(
    [
      {
        id: "moves",
        priority: 1,
        boxes: [
          { x: 10, y: 0, w: 30, h: 12 },
          { x: 10, y: 20, w: 30, h: 12 },
        ],
      },
      { id: "stuck", priority: 9, boxes: [{ x: 20, y: 4, w: 10, h: 4 }] },
      { id: "after", priority: 0, boxes: [{ x: 10, y: 22, w: 30, h: 12 }] },
    ],
    2,
    blocked,
  );
  // "moves" takes its second box; the lower-priority label that wanted the
  // same room then has none, and a label with no free box is not placed.
  assert.deepEqual([...placed.entries()], [["moves", 1]]);
});

check("a label's sides run from the preferred one round to the opposite", () => {
  const order = sideOrder([1, 0]);
  assert.equal(order.length, 8);
  assert.deepEqual(order[0], [1, 0]);
  assert.deepEqual(order[1], [1, 1]);
  assert.deepEqual(order[2], [1, -1]);
  assert.deepEqual(order[7], [-1, 0]);
  assert.equal(new Set(order.map((s) => s.join())).size, 8);
});

check("an empty label takes no spot", () => {
  const kept = pickLabels([
    { id: "empty", priority: 9, x: 0, y: 0, w: 0, h: 0 },
    { id: "real", priority: 1, x: 0, y: 0, w: 40, h: 12 },
  ]);
  assert.deepEqual([...kept], ["real"]);
});

check("the anchor outranks a contested subject, which outranks any mass", () => {
  assert.ok(labelPriority(0, false, 0) > labelPriority(1, true, 5000));
  assert.ok(labelPriority(1, true, 0) > labelPriority(1, false, 5000));
  assert.ok(labelPriority(1, false, 9) > labelPriority(2, false, 3));
});

// --- ring positions ---------------------------------------------

const ringOf = (count, groups = []) => {
  // `groups` are sizes of groups 0, 1, …; the rest of `count` is ungrouped.
  const nodes = [{ id: "anchor", hop: 0, cluster: null }];
  let n = 0;
  groups.forEach((size, g) => {
    for (let i = 0; i < size; i += 1) nodes.push({ id: `g${g}-${i}`, hop: 1, cluster: g });
    n += size;
  });
  for (let i = n; i < count; i += 1) nodes.push({ id: `u${i}`, hop: 1, cluster: null });
  return nodes;
};
const polar = (p) => ({ r: Math.hypot(p.x, p.y), a: Math.atan2(p.y, p.x) });
const turnFromTop = (a) => (((a + Math.PI / 2) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);

check("a sparse hop is one ring round the anchor at the centre", () => {
  const { positions, tracks } = ringPositions(ringOf(20), 966, 444);
  assert.equal(tracks, 1);
  assert.deepEqual(positions.anchor, { x: 0, y: 0 });
  const radii = new Set(
    Object.entries(positions)
      .filter(([id]) => id !== "anchor")
      .map(([, p]) => Math.round(polar(p).r)),
  );
  assert.equal(radii.size, 1);
});

check("a crowded hop takes the fewest tracks that give each subject enough arc", () => {
  const nodes = ringOf(149, [34, 27, 13, 7, 4, 3, 3, 3, 3, 2, 2, 2, 2]);
  const { positions, tracks, arcPx } = ringPositions(nodes, 966, 444);
  assert.equal(tracks, 4);
  assert.ok(arcPx >= MIN_ARC_PX, `${arcPx}px`);
  // One track fewer would not have been enough, and the same hop on a canvas
  // twice the size needs fewer tracks.
  assert.ok(ringPositions(nodes, 1932, 888).tracks < tracks);
  const radii = [...new Set(nodes.slice(1).map((n) => Math.round(polar(positions[n.id]).r)))];
  radii.sort((a, b) => a - b);
  assert.equal(radii.length, 4);
  // The innermost track is no nearer the centre than 40% of the outermost.
  assert.ok(radii[0] >= 0.4 * radii[3] - 1, `${radii}`);
  // Without groups the same 149 subjects need no gaps, and one track fewer.
  assert.equal(ringPositions(ringOf(149), 966, 444).tracks, 3);
});

check("no two subjects sit on top of each other", () => {
  const nodes = ringOf(149, [34, 27, 13, 7, 4, 3, 3, 3, 3, 2, 2, 2, 2]);
  const { positions } = ringPositions(nodes, 966, 444);
  const pts = Object.values(positions);
  let nearest = Infinity;
  for (let i = 0; i < pts.length; i += 1) {
    for (let j = i + 1; j < pts.length; j += 1) {
      nearest = Math.min(nearest, Math.hypot(pts[i].x - pts[j].x, pts[i].y - pts[j].y));
    }
  }
  assert.ok(nearest >= 40, `nearest pair ${nearest}`);
});

check("each group keeps one sector, in group order, the ungrouped last", () => {
  const sizes = [34, 27, 13, 7, 4];
  const nodes = ringOf(120, sizes);
  const { positions } = ringPositions(nodes, 966, 444);
  const span = (ids) => {
    const turns = ids.map((id) => turnFromTop(polar(positions[id]).a));
    return [Math.min(...turns), Math.max(...turns)];
  };
  const spans = sizes.map((size, g) =>
    span(Array.from({ length: size }, (_, i) => `g${g}-${i}`)),
  );
  spans.push(span(nodes.filter((n) => n.id.startsWith("u")).map((n) => n.id)));
  for (let i = 1; i < spans.length; i += 1) {
    assert.ok(spans[i][0] > spans[i - 1][1], `sector ${i} starts inside sector ${i - 1}`);
  }
});

check("a group's first-listed subjects sit nearest the anchor", () => {
  const nodes = ringOf(149, [34, 27, 13]);
  const { positions } = ringPositions(nodes, 966, 444);
  const first = polar(positions["g0-0"]).r;
  const last = polar(positions["g0-33"]).r;
  assert.ok(first < last, `${first} against ${last}`);
});

check("a second hop is a band of its own outside the first", () => {
  const nodes = ringOf(40, [10, 8]);
  for (let i = 0; i < 30; i += 1) nodes.push({ id: `far${i}`, hop: 2, cluster: null });
  const { positions } = ringPositions(nodes, 966, 444);
  const hop1 = nodes.filter((n) => n.hop === 1).map((n) => polar(positions[n.id]).r);
  const hop2 = nodes.filter((n) => n.hop === 2).map((n) => polar(positions[n.id]).r);
  assert.ok(Math.min(...hop2) - Math.max(...hop1) >= 190, "bands too close");
});

check("the same list and canvas give the same positions", () => {
  const nodes = ringOf(149, [34, 27, 13, 7, 4, 3]);
  assert.deepEqual(ringPositions(nodes, 966, 444), ringPositions(nodes, 966, 444));
});

check("a lone anchor and an empty render are placed without error", () => {
  assert.deepEqual(ringPositions([{ id: "a", hop: 0, cluster: null }], 966, 444).positions, {
    a: { x: 0, y: 0 },
  });
  assert.deepEqual(ringPositions([], 966, 444).positions, {});
});

check("the fit radius leaves the label margins", () => {
  assert.equal(fitRadiusPx(966, 444), (444 - 72) / 2);
  assert.ok(Math.abs(fitRadiusPx(340, 420) - (340 * 0.56) / 2) < 1e-9);
});

// --- a part opened without its anchor ----------------------------

// The groups found inside the largest part of the owner's store on
// 2026-11-28: 142 subjects in eleven groups.
const LARGEST_PART = [46, 19, 18, 16, 16, 14, 3, 3, 3, 2, 2];
const partOf = (groups, loose = 0) => {
  const nodes = ringOf(groups.reduce((a, b) => a + b, 0) + loose, groups);
  return nodes.filter((n) => n.id !== "anchor");
};

check("a part with no anchor keeps each group in one sector, in group order", () => {
  const nodes = partOf(LARGEST_PART);
  const { positions } = ringPositions(nodes, 966, 444, true);
  assert.equal(Object.keys(positions).length, 142);
  const spans = LARGEST_PART.map((size, g) => {
    const turns = Array.from({ length: size }, (_, i) =>
      turnFromTop(polar(positions[`g${g}-${i}`]).a),
    );
    return [Math.min(...turns), Math.max(...turns)];
  });
  for (let i = 1; i < spans.length; i += 1) {
    assert.ok(spans[i][0] > spans[i - 1][1], `sector ${i} starts inside sector ${i - 1}`);
  }
});

check("a part with no anchor gives every subject its arc and overlaps none", () => {
  for (const groups of [LARGEST_PART, [11, 8, 8, 6, 4, 3], [4, 4], [5]]) {
    const nodes = partOf(groups);
    const { positions, arcPx } = ringPositions(nodes, 966, 444, true);
    assert.ok(arcPx >= MIN_ARC_PX, `${groups}: ${arcPx}px`);
    const pts = Object.values(positions);
    let nearest = Infinity;
    for (let i = 0; i < pts.length; i += 1) {
      for (let j = i + 1; j < pts.length; j += 1) {
        nearest = Math.min(nearest, Math.hypot(pts[i].x - pts[j].x, pts[i].y - pts[j].y));
      }
    }
    assert.ok(nearest >= 40, `${groups}: nearest pair ${nearest}`);
  }
});

check("a part made of dozens of pairs still gives each subject its arc", () => {
  // The 47 smaller groups of the owner's most-connected subject on 2026-11-28:
  // 140 subjects, 29 of the groups pairs. With a full gap after every group
  // on every track the ring was mostly gaps and a subject got 12 px.
  const sizes = [8, 7, 6, 6, 6, 5, 5, 5, 4, 4, 4, 4, ...Array(6).fill(3), ...Array(29).fill(2)];
  const nodes = partOf(sizes);
  assert.equal(nodes.length, 140);
  const { positions, arcPx } = ringPositions(nodes, 966, 444, true);
  assert.ok(arcPx >= MIN_ARC_PX, `${arcPx}px`);
  const pts = Object.values(positions);
  let nearest = Infinity;
  for (let i = 0; i < pts.length; i += 1) {
    for (let j = i + 1; j < pts.length; j += 1) {
      nearest = Math.min(nearest, Math.hypot(pts[i].x - pts[j].x, pts[i].y - pts[j].y));
    }
  }
  assert.ok(nearest >= 40, `nearest pair ${nearest}`);
  // Each pair still keeps a sector of its own.
  const turnOf = (id) => turnFromTop(polar(positions[id]).a);
  for (let g = 19; g < sizes.length; g += 1) {
    assert.ok(turnOf(`g${g}-0`) > turnOf(`g${g - 1}-1`), `pair ${g} starts inside pair ${g - 1}`);
  }
});

check("with no anchor at the centre a small part sits nearer it", () => {
  const nodes = partOf([4, 4]);
  const without = Math.max(...Object.values(ringPositions(nodes, 966, 444, true).positions).map((q) => polar(q).r));
  const withAnchor = ringPositions(ringOf(8, [4, 4]), 966, 444).positions;
  const beside = Math.max(
    ...Object.entries(withAnchor)
      .filter(([id]) => id !== "anchor")
      .map(([, q]) => polar(q).r),
  );
  assert.ok(without < beside, `${without} against ${beside}`);
  // A list with an anchor is placed as before, whatever the flag's default.
  assert.deepEqual(ringPositions(ringOf(8, [4, 4]), 966, 444, false).positions, withAnchor);
});

check("the placement without an anchor is a pure function of the list and the canvas", () => {
  const nodes = partOf(LARGEST_PART);
  assert.deepEqual(ringPositions(nodes, 966, 444, true), ringPositions(nodes, 966, 444, true));
});

// --- an opened part: listed or drawn ---------------------------------

check("only a part no line can join is listed", () => {
  const part = (kind, members, links) => ({ scope_ref: "x", groups: [{ kind, members }], links });
  const toAnchor = [{ source: "x", target: "a" }, { source: "b", target: "x" }];
  // The subjects linked only to the anchor: every line of the render names it.
  assert.equal(listedNotDrawn(part("ungrouped", [{ unread: false }, {}], toAnchor)), true);
  // A subject past the read limit may link to another: the part is drawn.
  assert.equal(listedNotDrawn(part("ungrouped", [{ unread: true }, {}], toAnchor)), false);
  // A line between two of its subjects is drawn, whatever the member list says.
  const among = [...toAnchor, { source: "a", target: "b" }];
  assert.equal(listedNotDrawn(part("ungrouped", [{}, {}], among)), false);
  // Past the read limit, or with the member list cut at it, the members in
  // hand are not all of them: the part is drawn even when none is unread.
  const cut = { ...part("ungrouped", [{}, {}], toAnchor), notices: [{ knob: "graph.max_overview_subjects" }] };
  assert.equal(listedNotDrawn(cut), false);
  const other = { ...part("ungrouped", [{}, {}], toAnchor), notices: [{ knob: "graph.max_nodes" }, {}] };
  assert.equal(listedNotDrawn(other), true);
  // A group, the smaller groups and a render with no part are pictures.
  assert.equal(listedNotDrawn(part("group", [{}], toAnchor)), false);
  assert.equal(listedNotDrawn(part("smaller_groups", [{}], toAnchor)), false);
  assert.equal(listedNotDrawn({ scope_ref: "x", groups: [], links: [] }), false);
});

// --- notices ------------------------------------------------------

const NOTICES = [
  { kind: "note", where: "view", text: "3 group title(s) were written by …", short: "3 titles written by a model" },
  { kind: "scope", where: "view", text: "showing the group of A, B, C: 40 of 918 neighbours", short: null },
  { kind: "limit", where: "view", text: "12 particle(s) below … dropped", short: "12 claims below the confidence floor", knob: "min_particle_confidence" },
  { kind: "limit", where: "view", text: "showing 150 of 263 subjects (graph.max_nodes = 150) …", short: "149 of 262 subjects drawn", knob: "graph.max_nodes" },
  { kind: "limit", where: "panel", text: "2553 particle(s) beyond the per-subject panel cap omitted", short: "2553 claims not listed in a panel", knob: "graph.max_particles_per_subject" },
];

check("the line holds the limits on the view, the node cut first, then the notes", () => {
  const { line, full } = noticeLine(NOTICES);
  assert.deepEqual(
    line.map((n) => n.short),
    ["149 of 262 subjects drawn", "12 claims below the confidence floor", "3 titles written by a model"],
  );
  // Opened, the line lists every notice but the scope one, in the engine's order.
  assert.deepEqual(
    full.map((n) => n.kind + ":" + n.where),
    ["note:view", "limit:view", "limit:view", "limit:panel"],
  );
});

check("scope and a panel's cap alone leave no line", () => {
  assert.deepEqual(noticeLine([NOTICES[1], NOTICES[4]]).line, []);
  assert.deepEqual(noticeLine([]).line, []);
});

check("a notice this client does not know is shown as a limit on the view", () => {
  const { line } = noticeLine([{ kind: "advisory", where: "margin", text: "something new" }]);
  assert.deepEqual(line, [
    { kind: "limit", where: "view", text: "something new", short: "something new", knob: null },
  ]);
  // A bare sentence, as an engine with no `notices` sends it, reads the same way.
  assert.equal(noticeLine([{ text: "showing 150 of 412 subjects" }]).line.length, 1);
});

check("entries fold from the end, and the first never folds", () => {
  assert.equal(noticesThatFit([100, 100, 100], 14, 400, 60), 3);
  assert.equal(noticesThatFit([100, 100, 100], 14, 300, 60), 2);
  assert.equal(noticesThatFit([100, 100, 100], 14, 200, 60), 1);
  assert.equal(noticesThatFit([500], 14, 200, 60), 1);
  assert.equal(noticesThatFit([], 14, 200, 60), 0);
});

// --- the neighbourhood overview ---------------------------------

const TOP_HUB = [136, 99, 58, 55, 33, 32, 26, 19, 12, 11, 9, 8, 153, 255];

check("the parts run clockwise from the top: down the right, then up the left", () => {
  const { parts } = overviewLayout(TOP_HUB, 966, 444);
  assert.equal(parts.length, 14);
  const right = parts.slice(0, 7);
  const left = parts.slice(7);
  assert.ok(right.every((p) => p.x > 0 && p.side === "right"));
  assert.ok(left.every((p) => p.x < 0 && p.side === "left"));
  for (let i = 1; i < right.length; i += 1) assert.ok(right[i].y > right[i - 1].y);
  for (let i = 1; i < left.length; i += 1) assert.ok(left[i].y < left[i - 1].y);
});

check("no two marks touch, and none touches the anchor", () => {
  for (const [w, h] of [
    [966, 444],
    [360, 420],
    [1600, 900],
  ]) {
    for (const counts of [TOP_HUB, [1], [3, 1], [5, 4, 3, 2, 1], new Array(26).fill(7)]) {
      const { anchor, parts } = overviewLayout(counts, w, h);
      for (let i = 0; i < parts.length; i += 1) {
        const a = parts[i];
        assert.ok(Math.hypot(a.x, a.y) > a.r + anchor.r, `anchor ${w}x${h} ${i}`);
        for (let j = i + 1; j < parts.length; j += 1) {
          const b = parts[j];
          assert.ok(Math.hypot(a.x - b.x, a.y - b.y) > a.r + b.r, `${w}x${h} ${i}/${j}`);
        }
      }
    }
  }
});

// The overview of one part is placed by the same function and
// drawn without the anchor. These are the groups inside the seven parts of
// the owner's store that open as their groups (2026-11-28), with the smaller
// groups counted together as the last mark where there are any.
const PART_OVERVIEWS = [
  [46, 19, 18, 16, 16, 14, 3, 3, 3, 2, 2],
  [34, 17, 15, 9, 7, 5, 4, 3, 2, 2, 2, 2, 2],
  [12, 11, 10, 10, 5, 5, 3, 2],
  [29, 26, 11, 8, 4, 4, 3, 3, 2, 2, 2],
  [32, 17, 13, 9, 6, 5, 5, 3, 3, 3, 2, 2, 6],
  [28, 22, 13, 10, 7, 2],
  [12, 8, 4, 4],
];

check("the groups of a part: no two marks touch, and each stays on the canvas", () => {
  for (const [w, h] of [
    [966, 444],
    [480, 444],
  ]) {
    for (const counts of PART_OVERVIEWS) {
      const { parts } = overviewLayout(counts, w, h);
      assert.equal(parts.length, counts.length);
      for (let i = 0; i < parts.length; i += 1) {
        const a = parts[i];
        assert.ok(Math.abs(a.y) + a.r <= h / 2, `${w}x${h} ${i} leaves the canvas`);
        for (let j = i + 1; j < parts.length; j += 1) {
          const b = parts[j];
          assert.ok(Math.hypot(a.x - b.x, a.y - b.y) > a.r + b.r, `${w}x${h} ${i}/${j}`);
        }
      }
    }
  }
});

check("a part's area follows its count, above a floor", () => {
  const { parts } = overviewLayout([400, 100, 1], 966, 444);
  // A quarter of the count is half the radius.
  assert.ok(Math.abs(parts[1].r - parts[0].r / 2) < 1e-9);
  assert.equal(parts[2].r, OVERVIEW_MIN_R);
  assert.ok(parts.every((p) => p.r >= OVERVIEW_MIN_R));
});

check("every mark and its caption stay on the canvas", () => {
  const w = 966;
  const h = 444;
  const { parts, captionWidth } = overviewLayout(TOP_HUB, w, h);
  for (const p of parts) {
    assert.ok(Math.abs(p.y) + p.r <= h / 2);
    assert.ok(Math.abs(p.x) + p.r + captionWidth <= w / 2);
  }
});

check("the same counts and canvas give the same placement", () => {
  assert.deepEqual(overviewLayout(TOP_HUB, 966, 444), overviewLayout(TOP_HUB, 966, 444));
  const none = overviewLayout([], 966, 444);
  assert.deepEqual(none.parts, []);
  // Each part's band is the height the arc gives it: seven a side here.
  const { band, parts } = overviewLayout(TOP_HUB, 966, 444);
  assert.ok(Math.abs(parts[1].y - parts[0].y - band) < 1e-9);
  assert.equal(none.anchor.r, OVERVIEW_ANCHOR_R);
});

check("a caption wraps at spaces and says when it is cut", () => {
  assert.deepEqual(wrapCaption("uv.lock, pyproject.toml, main and 133 more", 24, 3), [
    "uv.lock, pyproject.toml,",
    "main and 133 more",
  ]);
  assert.deepEqual(wrapCaption("one two three four five six", 9, 2), ["one two", "three…"]);
  assert.deepEqual(wrapCaption("short", 24, 3), ["short"]);
  assert.deepEqual(wrapCaption("", 24, 3), []);
  // A word longer than a line is cut, never left to overflow.
  const long = wrapCaption("SECURITY_REVIEW_PROMPT_DELTA_20261024 notes", 12, 3);
  assert.ok(long.every((line) => line.length <= 12));
});

check("a written title is drawn above the caption, in the lines the part has", () => {
  const title = "Observer scope and contradiction handling";
  const caption = "15383730, b93c86e8, 342ede50";
  // No title: the caption as before.
  assert.deepEqual(overviewLabelLines(null, caption, 40, 3), [{ text: caption, kind: "caption" }]);
  // Three lines: the title takes up to two, the caption the rest.
  assert.deepEqual(overviewLabelLines(title, caption, 24, 3), [
    { text: "Observer scope and", kind: "title" },
    { text: "contradiction handling", kind: "title" },
    { text: "15383730, b93c86e8…", kind: "caption" },
  ]);
  // A narrow part: the title still takes two lines and the caption one.
  assert.deepEqual(overviewLabelLines("Release publishing", caption, 16, 3), [
    { text: "Release", kind: "title" },
    { text: "publishing", kind: "title" },
    { text: "15383730…", kind: "caption" },
  ]);
  // A title that fits on one line leaves the rest for the caption.
  assert.deepEqual(
    overviewLabelLines("Release publishing", caption, 40, 3).map((line) => line.kind),
    ["title", "caption"],
  );
  // Two lines: one each. One line: the title alone.
  assert.deepEqual(
    overviewLabelLines(title, caption, 24, 2).map((line) => line.kind),
    ["title", "caption"],
  );
  assert.deepEqual(
    overviewLabelLines(title, caption, 24, 1).map((line) => line.kind),
    ["title"],
  );
  assert.ok(overviewLabelLines(title, caption, 24, 1)[0].text.endsWith("…"));
});

// --- particle ids in the scope picker ----------------------------------------

// src/particleView.ts touches the DOM only inside its render functions, so
// its pure helpers load here.
const particleOut = join(mkdtempSync(join(tmpdir(), "particle-view-")), "particle.mjs");
await esbuild.build({
  entryPoints: [join(WEB, "src/particleView.ts")],
  bundle: true,
  format: "esm",
  platform: "node",
  outfile: particleOut,
  logLevel: "silent",
});
const { particleHash, particleIdOf } = await import(pathToFileURL(particleOut).href);

check("a typed value is a particle id only when it is a full id", () => {
  const id = "72ab885e-32c1-4b6b-bda3-8153bf1888c7";
  assert.equal(particleIdOf(id), id);
  assert.equal(particleIdOf(`  ${id}\n`), id);
  // The prefixes the CLI prints.
  assert.equal(particleIdOf(`p-${id}`), id);
  assert.equal(particleIdOf(`p:${id}`), id);
  // The route answers no short form, and a question is not an id.
  assert.equal(particleIdOf("72ab885e"), null);
  assert.equal(particleIdOf(`who retired ${id}`), null);
  assert.equal(particleIdOf(""), null);
});

check("a particle id is passed on as typed", () => {
  // The route matches the id exactly, so its case is not changed.
  const upper = "72AB885E-32C1-4B6B-BDA3-8153BF1888C7";
  assert.equal(particleIdOf(upper), upper);
});

check("a particle's page is addressed by its id alone", () => {
  const id = "72ab885e-32c1-4b6b-bda3-8153bf1888c7";
  assert.equal(particleHash(id), `#/browse?particle_id=${id}`);
});

console.log(`graph marks: ${passed} checks passed`);
