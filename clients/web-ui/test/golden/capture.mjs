/*
 * Golden capture of the web UI's curation feed (step 1).
 *
 * Renders every example card in ../../../curation-core/fixtures/cards.json
 * through the real feed (src/feed.ts with the real API client), presses each
 * control, answers each sheet from a fixed script, and records what the feed
 * drew, which sheets it opened and the exact requests it sent. The result is
 * the baseline the shared curation core must reproduce (step 2) and the web
 * UI must still produce once it runs on the core (step 3).
 *
 *   node test/golden/capture.mjs           # write fixtures/golden.json
 *   node test/golden/capture.mjs --check   # fail if the feed's output changed
 */
import assert from "node:assert/strict";
import esbuild from "esbuild";
import { mkdtempSync, readFileSync, writeFileSync } from "fs";
import { tmpdir } from "os";
import { dirname, join, resolve } from "path";
import { fileURLToPath, pathToFileURL } from "url";
import { Element, document, dump } from "./dom.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const WEB = resolve(HERE, "../..");
const FIXTURES = resolve(WEB, "../curation-core/fixtures");
const GOLDEN = join(FIXTURES, "golden.json");
const ENGINE = "http://engine.test";

globalThis.document = document;
// What the feed's swipe reads of the page: no text is selected, and its
// `instanceof Element` test sees the fake DOM's class.
// The busy note's slow-answer timer never fires: every scripted answer is
// immediate, and the timer is cleared when it lands.
globalThis.window = {
  getSelection: () => ({ toString: () => "" }),
  setTimeout: () => 0,
  clearTimeout: () => {},
};
globalThis.Element = Element;

// --- Bundle the real feed, with sheet.ts replaced by the scripted stub ------

const out = join(mkdtempSync(join(tmpdir(), "golden-")), "feed.mjs");
await esbuild.build({
  stdin: {
    contents:
      'export { CurationFeed } from "./src/feed";\n' +
      'export { ParticlesApiClient } from "./src/api";\n',
    resolveDir: WEB,
    loader: "ts",
  },
  bundle: true,
  format: "esm",
  platform: "neutral",
  outfile: out,
  logLevel: "error",
  plugins: [
    {
      name: "golden-sheet",
      setup(build) {
        build.onResolve({ filter: /(^|\/)sheet$/ }, () => ({
          path: join(HERE, "sheet-stub.mjs"),
        }));
      },
    },
  ],
});
const { CurationFeed, ParticlesApiClient } = await import(pathToFileURL(out).href);

// --- The scripted engine and operator ---------------------------------------

/** Fixed answers to a sheet's fields, by field name, so every run is the same. */
const ANSWERS = {
  subject: "Example subject",
  subjects: "Alpha, Beta",
  content: "Scripted revised claim",
  entry_id: "entry-1",
  text: "Scripted source text",
  note: "scripted note",
};

function answer(spec) {
  const out = {};
  for (const f of spec.fields ?? []) {
    if (f.type === "choice") out[f.name] = f.options?.[0]?.value ?? "";
    // A checkbox list keeps what it checked at first, else checks the first option.
    else if (f.type === "choices") out[f.name] = f.value ?? f.options?.[0]?.value ?? "";
    else out[f.name] = ANSWERS[f.name] ?? f.value ?? `scripted ${f.name}`;
  }
  return out;
}

/** Plain data of a sheet spec (labels, messages, fields, options). */
function sheetData(spec) {
  return JSON.parse(JSON.stringify(spec));
}

async function flush() {
  for (let i = 0; i < 30; i++) await new Promise((r) => setImmediate(r));
}

/**
 * Mount the feed on one queue response. `respond(method, path, body)` returns
 * `{status, body}` or undefined for a plain 200 `{}`. `queue` may be a
 * function returning the queue answer as `{status, body}`, or a promise of
 * it, for a queue that fails or is slow. `start: false` leaves the first load
 * to the caller.
 */
async function mount(queue, respond = () => undefined, sheet = "answer", extraDeps = {}, start = true) {
  const trace = { sheets: [], requests: [] };
  globalThis.__goldenSheet = async (spec) => {
    trace.sheets.push(sheetData(spec));
    if (sheet === "cancel") return null;
    if (typeof sheet === "function") return sheet(spec, trace.sheets.length);
    return answer(spec);
  };
  const fetchFn = async (url, init) => {
    const path = url.slice(ENGINE.length);
    const body = init.body === undefined ? undefined : JSON.parse(init.body);
    const method = init.method;
    let res;
    if (method === "GET" && path.startsWith("/curation?") || path === "/curation") {
      // A fresh copy per answer: the feed edits a source card in place when
      // one of its beliefs is resolved, which must not leak between runs.
      res = typeof queue === "function" ? await queue() : { status: 200, body: structuredClone(queue) };
    } else if (method === "GET" && /^\/particles\/[^/]+\/subject-suggestions\?limit=3$/.test(path)) {
      // The read behind a row's subject buttons. Like the queue
      // load it is the feed's own, made for every subjectless row drawn, so it
      // is answered here and not recorded with an action's requests.
      res = { status: 200, body: NEARBY };
    } else {
      trace.requests.push(body === undefined ? { method, path } : { method, path, body });
      res = respond(method, path, body) ?? { status: 200, body: {} };
    }
    return {
      status: res.status,
      ok: res.status >= 200 && res.status < 300,
      json: async () => res.body,
    };
  };
  const client = new ParticlesApiClient(
    { baseUrl: ENGINE, bearerToken: "token", allowUnauthenticated: false },
    fetchFn,
  );
  const root = document.createElement("main");
  let needsSettings = 0;
  const feed = new CurationFeed(root, {
    client,
    reviewerId: "reviewer-1",
    onNeedsSettings: () => needsSettings++,
    ...extraDeps,
  });
  if (start) {
    await feed.refresh();
    await flush();
  }
  return { feed, root, trace, needsSettings: () => needsSettings };
}

function queueOf(card, openCount = 9) {
  return { cards: [card], count: 1, open_count: openCount, semantic_skipped: false };
}

/** The card's own gesture buttons (not a member belief's). */
function topButtons(root) {
  const card = root.querySelector(".card");
  if (!card) return [];
  const holder = card.children[card.children.length - 1];
  const row = holder.querySelector(".gestures") ?? holder.children[0];
  return row ? row.children.filter((b) => b.tagName === "BUTTON") : [];
}

function label(btn) {
  return btn.childNodes.length ? btn.childNodes[0].textContent : "";
}

function after(root) {
  return {
    banners: root.querySelectorAll(".banner").map((b) => [b.className, b.textContent]),
    card: root.querySelector(".card") ? root.querySelector(".card").querySelector(".kind").textContent : null,
    header: root.querySelector(".session-count")?.textContent ?? null,
  };
}

/**
 * What the suggestions route answers for any belief; the same
 * list as the core's test harness (`NEARBY` in curation-core/test/harness.mts).
 */
const NEARBY = [
  { subject: { id: "22222222-2222-4222-8222-222222222222", canonical_name: "operator-guide.md" }, named: true, neighbours: 0 },
  { subject: { id: "44444444-4444-4444-8444-444444444444", canonical_name: "curation queue" }, named: true, neighbours: 2 },
  { subject: { id: "55555555-5555-4555-8555-555555555555", canonical_name: "particles-engine-py" }, named: false, neighbours: 7 },
];

/** The whole card as `GET /curation/cards/{key}` answers it; the core's `fullCard` in its harness. */
function fullCard(card) {
  const full = structuredClone(card);
  const briefed = new Map((card.particles ?? []).map((b) => [b.particle_id, b]));
  const suggested = card.suggested_subjects ?? {};
  full.particles = (card.particle_ids ?? []).map((id, i) => ({
    particle_id: id,
    content: `Full brief ${i}`,
    effective_confidence: 0.5,
    status: "ACTIVE",
    subject_labels: [],
    ...((suggested[id] ?? []).length ? { suggested_subjects: briefed.get(id)?.suggested_subjects ?? suggested[id] } : {}),
  }));
  const ids = card.particle_ids ?? [];
  const some = ids.some((id) => (suggested[id] ?? []).length > 0);
  if (card.kind === "subjectless_source" && some) {
    full.suggested_gestures = ids.some((id) => !(suggested[id] ?? []).length) ? ["dismiss", "snooze"] : ["snooze"];
  }
  return full;
}

/** The gesture rows of a card's beliefs, without the rows of subject buttons. */
function memberRows(root) {
  return root.querySelector(".refs").querySelectorAll(".gestures").filter((r) => !r.classList.contains("nearby-subjects"));
}

function refButton(root, cls) {
  return root.querySelector(".refs").children.find((c) => c.tagName === "BUTTON" && c.classList.contains(cls));
}

/** Engine answers that let each multi-step flow run to its end. */
function engine(card) {
  return (method, path, body) => {
    if (path.match(/^\/corpus\/[^/]+\/retract$/) && body?.dry_run) {
      return { status: 200, body: { retracted_ids: ["r-1", "r-2"] } };
    }
    if (/^\/particles\/[^/]+\/subjects\/accept$/.test(path)) {
      return { status: 200, body: { particle_id: "p", event_id: "event-accept-1", subject_ids: ["22222222-2222-4222-8222-222222222222"], subjects: [] } };
    }
    if (method === "GET" && path.startsWith("/curation/cards/")) {
      return { status: 200, body: fullCard(card) };
    }
    return undefined;
  };
}

// --- Scenarios ---------------------------------------------------------------

const { cards } = JSON.parse(readFileSync(join(FIXTURES, "cards.json"), "utf8"));
const golden = { comment: "Captured from clients/web-ui/src/feed.ts by test/golden/capture.mjs.", cards: {}, queue: {} };

for (const card of cards) {
  const entry = { view: null, actions: [], members: [], swipe: {} };
  const base = await mount(queueOf(card));
  entry.view = dump(base.root);

  for (const [i, btn] of topButtons(base.root).entries()) {
    const name = label(btn);
    const disabled = !!btn.disabled;
    if (disabled) {
      entry.actions.push({ label: name, disabled: true });
      continue;
    }
    for (const mode of ["answer", "cancel"]) {
      const m = await mount(queueOf(card), engine(card), mode);
      topButtons(m.root)[i].onclick();
      await flush();
      if (mode === "cancel" && m.trace.sheets.length === 0) continue;
      entry.actions.push({ label: name, mode, sheets: m.trace.sheets, requests: m.trace.requests, after: after(m.root) });
    }
  }
  if (card.kind === "uncited_url" && card.corpus_url?.startsWith("http")) {
    // The deposit fallback: the engine cannot fetch the URL (HTTP 400).
    const m = await mount(queueOf(card), (method, path) =>
      path === "/corpus/deposit/url" ? { status: 400, body: { detail: "fetch failed" } } : undefined,
    );
    topButtons(m.root).find((b) => label(b) === "Deposit").onclick();
    await flush();
    entry.actions.push({ label: "Deposit", mode: "url-fails", sheets: m.trace.sheets, requests: m.trace.requests, after: after(m.root) });
  }

  // A source card's member beliefs carry their own gestures.
  if (card.kind === "subjectless_source") {
    const probe = await mount(queueOf(card));
    const rows = memberRows(probe.root);
    for (const [j, btn] of (rows[0]?.children ?? []).entries()) {
      const m = await mount(queueOf(card), engine(card));
      memberRows(m.root)[0].children[j].onclick();
      await flush();
      entry.members.push({ label: btn.textContent, sheets: m.trace.sheets, requests: m.trace.requests, view: dump(m.root.querySelector(".card")) });
    }
    if (refButton(probe.root, "show-all")) {
      const m = await mount(queueOf(card), engine(card));
      refButton(m.root, "show-all").onclick();
      await flush();
      entry.showAll = { requests: m.trace.requests, view: dump(m.root.querySelector(".card")) };
    }
    if (refButton(probe.root, "others-fold")) {
      // the fold opens the others, and Dismiss, offered only
      // there, names them and leaves the suggested beliefs on the card.
      const m = await mount(queueOf(card), engine(card));
      const fold = refButton(m.root, "others-fold");
      const line = fold.textContent;
      fold.onclick();
      await flush();
      entry.others = { label: line, requests: [...m.trace.requests], view: dump(m.root.querySelector(".card")) };
      const before = m.trace.requests.length;
      topButtons(m.root).find((b) => label(b) === "Dismiss").onclick();
      await flush();
      entry.others.dismiss = { requests: m.trace.requests.slice(before), view: dump(m.root.querySelector(".card")) };
    }
  }

  // A subjectless belief's nearest subjects are buttons under its claim.
  {
    const probe = await mount(queueOf(card));
    const first = probe.root.querySelector(".refs")?.querySelector(".nearby-subjects");
    if (first) {
      const m = await mount(queueOf(card), engine(card));
      const btn = m.root.querySelector(".refs").querySelector(".nearby-subjects").children[0];
      const name = btn.textContent;
      btn.onclick();
      await flush();
      const el = m.root.querySelector(".card");
      entry.nearby = { label: name, sheets: m.trace.sheets, requests: m.trace.requests, after: after(m.root), view: el ? dump(el) : null };
    }
  }

  for (const [dir, dx] of [["right", 200], ["left", -200]]) {
    const m = await mount(queueOf(card), engine(card));
    const el = m.root.querySelector(".card");
    // A mouse drag from an empty part of the card, as a browser sends it.
    const mouse = { pointerType: "mouse", pointerId: 1, target: null };
    el.dispatch("pointerdown", { ...mouse, clientX: 0, button: 0 });
    el.dispatch("pointermove", { ...mouse, clientX: dx, buttons: 1 });
    el.dispatch("pointerup", { ...mouse });
    await flush();
    entry.swipe[dir] = { sheets: m.trace.sheets.map((s) => s.title), requests: m.trace.requests, after: after(m.root) };
  }
  golden.cards[card.fixture] = entry;
}

// Error answers, on one plain card (outcomes).
const plain = cards.find((c) => c.key === "stale:errors");
golden.errors = {};
for (const [status, body] of [
  [401, {}],
  [403, { detail: "Belief writes are disabled for store 'default'." }],
  [404, { detail: "No open card with key 'stale:errors'." }],
  [422, { detail: [{ loc: ["body", "particle_id"], msg: "field required" }] }],
  [500, {}],
  [503, { detail: "This engine has no PARTICLES_API_KEY, so it serves reads only." }],
]) {
  const m = await mount(queueOf(plain), () => ({ status, body }));
  topButtons(m.root).find((b) => label(b) === "Still true").onclick();
  await flush();
  golden.errors[status] = { requests: m.trace.requests, view: dump(m.root) };
}

// Queue-level drawing: empty batches, the semantic notice, a refused token.
for (const [name, q] of [
  ["empty-clear", { cards: [], count: 0, open_count: 0 }],
  ["empty-batch-done", { cards: [], count: 0, open_count: 5 }],
  ["semantic-skipped", { ...queueOf(plain), semantic_skipped: true }],
  ["batch-equals-open", queueOf(plain, 1)],
]) {
  const m = await mount(q);
  golden.queue[name] = dump(m.root);
}

// --- A linked card (`#/curate?card=<key>`) -----------------------------------
// Asserted here and not recorded: the golden file is the pre-core baseline, and
// this is the web UI's own route. The feed looks the card up by key, shows it
// ahead of the batch, keeps it there across a refresh, and tells the shell
// when it is handled or is not open.
{
  const conflict = cards.find((c) => c.kind === "inconsistency");
  const lookup = { method: "GET", path: `/curation/cards/${encodeURIComponent(conflict.key)}` };
  let done = 0;
  const m = await mount(queueOf(plain), engine(conflict), "answer", { onLinkedDone: () => done++ });
  const head = () => m.root.querySelector(".card")?.querySelector(".kind").childNodes[1].textContent;
  assert.ok(plain.title && conflict.title && plain.title !== conflict.title);
  assert.equal(head(), plain.title);

  m.feed.attach(m.root, conflict.key);
  await flush();
  assert.deepEqual(m.trace.requests, [lookup]);
  assert.equal(head(), conflict.title, "the linked card leads the batch");
  assert.equal(after(m.root).header, "Top 2 of 9 cards open, by leverage");

  m.feed.attach(m.root, conflict.key);
  await flush();
  assert.deepEqual(m.trace.requests, [lookup], "a re-attach does not look it up again");

  await m.feed.refresh();
  await flush();
  assert.equal(head(), conflict.title, "a refresh keeps the linked card first");
  assert.equal(done, 0);

  topButtons(m.root).find((b) => label(b) === "Snooze").onclick();
  await flush();
  assert.equal(done, 1, "handling the card tells the shell to drop it from the address");
  assert.equal(head(), plain.title);

  // No open card with that key: the feed says so and keeps its batch.
  let gone = 0;
  const n = await mount(
    queueOf(plain),
    () => ({ status: 404, body: { detail: "No open card with key 'x'." } }),
    "answer",
    { onLinkedDone: () => gone++ },
  );
  n.feed.attach(n.root, conflict.key);
  await flush();
  assert.deepEqual(after(n.root).banners, [
    ["banner info", "That conflict has no open card. It has been settled or closed."],
  ]);
  assert.equal(n.root.querySelector(".card").querySelector(".kind").childNodes[1].textContent, plain.title);
  assert.equal(gone, 1);

  const titleOf = (root) => root.querySelector(".card")?.querySelector(".kind").childNodes[1].textContent;

  // The lookup itself fails: the feed says why and keeps the key in the
  // address, so a reload asks again.
  let dropped = 0;
  const f = await mount(queueOf(plain), () => ({ status: 500, body: {} }), "answer", {
    onLinkedDone: () => dropped++,
  });
  f.feed.attach(f.root, conflict.key);
  await flush();
  assert.deepEqual(after(f.root).banners, [["banner error", "Engine returned HTTP 500."]]);
  assert.equal(dropped, 0);

  // A slow queue: the linked card is drawn, and can be handled, while the
  // queue behind it is still building.
  let release;
  const gate = new Promise((r) => (release = r));
  let handled = 0;
  const s = await mount(
    async () => {
      await gate;
      return { status: 200, body: queueOf(plain) };
    },
    engine(conflict),
    "answer",
    { onLinkedDone: () => handled++ },
    false,
  );
  s.feed.attach(s.root, conflict.key);
  await flush();
  assert.equal(titleOf(s.root), conflict.title, "the linked card is drawn while the queue builds");
  assert.ok(s.root.querySelector(".empty"), "the building notice is still shown");
  assert.equal(s.root.querySelector(".session-count"), null);
  topButtons(s.root).find((b) => label(b) === "Snooze").onclick();
  await flush();
  assert.equal(handled, 1);
  assert.equal(titleOf(s.root), undefined, "handled while building: only the notice is left");
  release();
  await flush();
  assert.equal(titleOf(s.root), plain.title);

  // A failed queue does not hide the card the link asked for.
  const q = await mount(() => ({ status: 500, body: {} }), engine(conflict), "answer", {}, false);
  q.feed.attach(q.root, conflict.key);
  await flush();
  assert.equal(titleOf(q.root), conflict.title, "the linked card is drawn beside the queue's error");
  assert.deepEqual(after(q.root).banners, [["banner error", "Engine returned HTTP 500."]]);
}

// --- Write or check ----------------------------------------------------------

const text = `${JSON.stringify(golden, null, 1)}\n`;
if (process.argv.includes("--check")) {
  const prior = readFileSync(GOLDEN, "utf8");
  if (prior !== text) {
    const a = JSON.parse(prior);
    const diffs = [];
    for (const k of new Set([...Object.keys(a.cards), ...Object.keys(golden.cards)])) {
      if (JSON.stringify(a.cards[k]) !== JSON.stringify(golden.cards[k])) diffs.push(`card ${k}`);
    }
    for (const sect of ["errors", "queue"]) {
      if (JSON.stringify(a[sect]) !== JSON.stringify(golden[sect])) diffs.push(sect);
    }
    console.error(`golden: the feed's output changed: ${diffs.join(", ") || "header"}`);
    process.exit(1);
  }
  console.log(`golden: unchanged (${Object.keys(golden.cards).length} cards)`);
} else {
  writeFileSync(GOLDEN, text);
  console.log(`golden: wrote ${GOLDEN} (${Object.keys(golden.cards).length} cards)`);
}
