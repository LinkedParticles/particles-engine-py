/*
 * Measure where the subjects of real opened parts are placed with no anchor:
 * the arc each subject gets and how near two of them sit.
 *
 * It reads the payloads `scripts/measure_graph_opened_parts.py --dump DIR`
 * wrote, one file per opened part, and runs each through the pure placement
 * the web UI uses (`ringPositions` in src/graphMarks.ts) at a reference
 * canvas. No DOM and no Cytoscape.
 *
 *   node test/graph/measure_parts.mjs DIR [width height]
 *
 * It prints one JSON document and exits non-zero when a part with a line
 * between two of its subjects misses the bars: MIN_ARC_PX of arc for every
 * subject, and no two subjects nearer than NEAREST canvas units. A part with
 * no such line is the one the web UI lists and does not draw; it is reported
 * and not held to the bars.
 */
import esbuild from "esbuild";
import { mkdtempSync, readdirSync, readFileSync } from "fs";
import { tmpdir } from "os";
import { dirname, join, resolve } from "path";
import { fileURLToPath, pathToFileURL } from "url";

/** The spacing the unit checks hold a ring to (test/graph/check.mjs). */
const NEAREST = 40;

const [dir, w, h] = process.argv.slice(2);
if (!dir) {
  console.error("usage: node test/graph/measure_parts.mjs DIR [width height]");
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
const { MIN_ARC_PX, ringPositions } = await import(pathToFileURL(out).href);

const nearestPair = (positions) => {
  const pts = Object.values(positions);
  let nearest = Infinity;
  for (let i = 0; i < pts.length; i += 1) {
    for (let j = i + 1; j < pts.length; j += 1) {
      nearest = Math.min(nearest, Math.hypot(pts[i].x - pts[j].x, pts[i].y - pts[j].y));
    }
  }
  return nearest;
};

const parts = [];
let failed = 0;
for (const name of readdirSync(dir).sort()) {
  if (!/-part-\d+\.json$/.test(name)) continue;
  const data = JSON.parse(readFileSync(join(dir, name), "utf8"));
  const anchor = data.scope_ref;
  const group = (data.groups ?? [])[0];
  const nodes = data.nodes
    .filter((n) => n.subject_id !== anchor)
    .map((n) => ({ id: n.subject_id, hop: n.hop ?? 0, cluster: n.cluster ?? null }));
  const among = (data.links ?? []).filter((l) => l.source !== anchor && l.target !== anchor);
  const placed = ringPositions(nodes, width, height, true);
  const nearest = nodes.length > 1 ? nearestPair(placed.positions) : null;
  const drawn = among.length > 0;
  const ok =
    !drawn ||
    (placed.arcPx >= MIN_ARC_PX &&
      Object.keys(placed.positions).length === nodes.length &&
      (nearest === null || nearest >= NEAREST));
  if (!ok) failed += 1;
  parts.push({
    file: name,
    kind: group?.kind,
    subjects: nodes.length,
    lines_among: among.length,
    drawn_as_a_picture: drawn,
    tracks: placed.tracks,
    arc_px: Number.isFinite(placed.arcPx) ? Math.round(placed.arcPx * 10) / 10 : null,
    nearest_pair: nearest === null ? null : Math.round(nearest * 10) / 10,
    ok,
  });
}

const drawnParts = parts.filter((p) => p.drawn_as_a_picture);
console.log(
  JSON.stringify(
    {
      canvas: [width, height],
      bars: { min_arc_px: MIN_ARC_PX, nearest_pair: NEAREST },
      parts: parts.length,
      drawn: drawnParts.length,
      failed,
      least_arc_px: Math.min(...drawnParts.map((p) => p.arc_px)),
      least_nearest_pair: Math.min(...drawnParts.map((p) => p.nearest_pair ?? Infinity)),
      most_tracks: Math.max(...drawnParts.map((p) => p.tracks)),
      detail: parts,
    },
    null,
    1,
  ),
);
process.exit(failed ? 1 : 0);
