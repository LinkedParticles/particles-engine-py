/*
 * Measure the lines of real opened parts as the page draws them:
 * how many pairs of lines cross, and how many lines run through the middle
 * of the picture, under the ring placement and under the force layout.
 *
 * It reads the payloads `scripts/measure_graph_part_crowding.py --dump DIR`
 * wrote, one file per opened part, leaves the anchor out as the page does,
 * and places the part's subjects with the pure placement the
 * web UI uses (`ringPositions` in src/graphMarks.ts) at a reference canvas.
 * A line is the straight segment between two subjects that share a particle.
 *
 *   node test/graph/measure_part_lines.mjs DIR [width height]
 *
 * The force layout is Cytoscape's `cose`, run headless from the vendored
 * build with the options the page passes and seeded from the ring placement,
 * as the page seeds it. Headless there are no label sizes, so
 * `nodeDimensionsIncludeLabels` is off and every node is 30 units across:
 * the figures are a proxy for the page's force layout, not a copy of it. It
 * is run five times a part, because two runs differ, and the median run is
 * reported with the least and the most crossings.
 *
 * It prints one JSON document. It holds nothing to a bar.
 */
import esbuild from "esbuild";
import { mkdtempSync, readdirSync, readFileSync } from "fs";
import { createRequire } from "module";
import { tmpdir } from "os";
import { dirname, join, resolve } from "path";
import { fileURLToPath, pathToFileURL } from "url";

const [dir, w, h] = process.argv.slice(2);
if (!dir) {
  console.error("usage: node test/graph/measure_part_lines.mjs DIR [width height]");
  process.exit(2);
}
const width = Number(w ?? 966);
const height = Number(h ?? 444);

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
const { ringPositions } = await import(pathToFileURL(out).href);
const cytoscape = createRequire(import.meta.url)(
  join(WEB, "../../artifacts/graph/cytoscape.min.js"),
);

/** Whether two segments cross at a point that is an end of neither. */
const crosses = (p, q, r, s) => {
  const side = (a, b, c) => Math.sign((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x));
  return side(p, q, r) * side(p, q, s) < 0 && side(r, s, p) * side(r, s, q) < 0;
};

/** What a placement makes of the lines: crossings, and lines through the middle. */
const lineFigures = (positions, lines) => {
  const pts = Object.values(positions);
  const cx = pts.reduce((sum, p) => sum + p.x, 0) / pts.length;
  const cy = pts.reduce((sum, p) => sum + p.y, 0) / pts.length;
  const reach = Math.max(...pts.map((p) => Math.hypot(p.x - cx, p.y - cy)), 1);
  const segs = lines.map(([a, b]) => [positions[a], positions[b], a, b]);
  let crossings = 0;
  for (let i = 0; i < segs.length; i += 1) {
    for (let j = i + 1; j < segs.length; j += 1) {
      const [p, q, a, b] = segs[i];
      const [r, s, c, d] = segs[j];
      if (a === c || a === d || b === c || b === d) continue;
      if (crosses(p, q, r, s)) crossings += 1;
    }
  }
  const lengths = segs.map(([p, q]) => Math.hypot(p.x - q.x, p.y - q.y) / (2 * reach));
  // A line passes the middle when it comes within a quarter of the picture's
  // reach of its centre.
  const throughMiddle = segs.filter(([p, q]) => {
    const dx = q.x - p.x;
    const dy = q.y - p.y;
    const len2 = dx * dx + dy * dy || 1;
    const t = Math.max(0, Math.min(1, ((cx - p.x) * dx + (cy - p.y) * dy) / len2));
    return Math.hypot(p.x + t * dx - cx, p.y + t * dy - cy) < reach / 4;
  }).length;
  const round = (x) => Math.round(x * 1000) / 1000;
  return {
    crossings,
    crossings_per_line: lines.length ? round(crossings / lines.length) : 0,
    lines_through_the_middle: throughMiddle,
    mean_line_length_share_of_width: lengths.length
      ? round(lengths.reduce((a, b) => a + b, 0) / lengths.length)
      : 0,
    lines_longer_than_half_the_width: lengths.filter((x) => x > 0.5).length,
    reach: Math.round(reach),
  };
};

/** The page's force layout, headless, seeded from `positions`. */
const forcePositions = (ids, lines, positions) => {
  const cy = cytoscape({
    headless: true,
    styleEnabled: true,
    style: [{ selector: "node", style: { width: 30, height: 30 } }],
    elements: [
      ...ids.map((id) => ({ group: "nodes", data: { id }, position: { ...positions[id] } })),
      ...lines.map(([a, b], i) => ({ group: "edges", data: { id: `e${i}`, source: a, target: b } })),
    ],
  });
  cy.layout({
    name: "cose",
    animate: false,
    randomize: false,
    fit: false,
    nodeDimensionsIncludeLabels: false,
    idealEdgeLength: 110,
    nodeOverlap: 20,
    nodeRepulsion: 1200000,
    gravity: 10,
  }).run();
  const placed = {};
  cy.nodes().forEach((n) => {
    placed[n.id()] = { ...n.position() };
  });
  cy.destroy();
  return placed;
};

const FORCE_RUNS = 5;

const parts = [];
for (const name of readdirSync(dir).sort()) {
  if (!/-part-\d+\.json$/.test(name)) continue;
  const data = JSON.parse(readFileSync(join(dir, name), "utf8"));
  const anchor = data.scope_ref;
  const group = (data.groups ?? [])[0];
  const nodes = data.nodes
    .filter((n) => n.subject_id !== anchor)
    .map((n) => ({ id: n.subject_id, hop: n.hop ?? 0, cluster: n.cluster ?? null }));
  const lines = (data.links ?? [])
    .filter((l) => l.source !== anchor && l.target !== anchor)
    .map((l) => [l.source, l.target]);
  if (!lines.length) continue;
  const placed = ringPositions(nodes, width, height, true);
  const rings = lineFigures(placed.positions, lines);
  const ids = nodes.map((n) => n.id);
  // The force layout does not give the same picture twice, so it is run
  // FORCE_RUNS times and reported as a range.
  const runs = Array.from({ length: FORCE_RUNS }, () =>
    lineFigures(forcePositions(ids, lines, placed.positions), lines),
  ).sort((a, b) => a.crossings - b.crossings);
  const force = runs[Math.floor(runs.length / 2)];
  const clusterOf = Object.fromEntries(nodes.map((n) => [n.id, n.cluster]));
  const inside = lines.filter(([a, b]) => clusterOf[a] !== null && clusterOf[a] === clusterOf[b]);
  parts.push({
    file: name,
    part_key: `${anchor}:${group?.part}`,
    kind: group?.kind,
    subjects: nodes.length,
    lines: lines.length,
    tracks: placed.tracks,
    arc_px: Math.round(placed.arcPx * 10) / 10,
    rings,
    // The same placement with only the lines inside one group drawn.
    rings_lines_inside_groups: {
      lines: inside.length,
      crossings: lineFigures(placed.positions, inside).crossings,
    },
    force,
    force_crossings_least: runs[0].crossings,
    force_crossings_most: runs[runs.length - 1].crossings,
    force_is_repeatable: runs[0].crossings === runs[runs.length - 1].crossings,
    // How much wider the force layout spreads the part than the rings do:
    // above 1, a fitted picture is zoomed out by that much.
    force_reach_over_rings: Math.round((force.reach / rings.reach) * 100) / 100,
  });
}

console.log(JSON.stringify({ canvas: [width, height], parts }, null, 1));
