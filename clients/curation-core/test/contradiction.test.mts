/*
 * A contradiction card holds both claims of the pair, the finding's claim
 * first (the owner's live run, 2026-12-07: a card showing one claim could not
 * be judged). Its boxes say which is which, and its gestures rule on the
 * first claim alone.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { type CurationCard, cardView } from "../src/index.ts";
import { engineFor, loadCards, run } from "./harness.mts";

const CONTRADICTION = loadCards().find((c) => c.kind === "contradiction") as CurationCard;
const [THIS, OTHER] = CONTRADICTION.particle_ids!;

test("its two boxes say which claim the gestures act on", () => {
  const view = cardView(CONTRADICTION, { readOnly: false });
  const order = view.refs.map((r) => (r.type === "side" ? r.label : r.type === "brief" ? r.brief.particleId : r.type));
  assert.deepEqual(order.slice(0, 4), ["This claim", THIS, "Contradicting claim", OTHER]);
});

test("retract retracts this claim alone, never the whole source", async () => {
  const done = await run("retract", CONTRADICTION, engineFor(CONTRADICTION));
  assert.equal(done.forms.length, 1);
  assert.equal(done.forms[0].title, "Retract belief");
  assert.equal(done.requests.length, 1);
  assert.equal(done.requests[0].path, `/particles/${THIS}/retract`);
  assert.equal(done.resolved, true);
});

test("edit supersedes this claim", async () => {
  const done = await run("supersede", CONTRADICTION, engineFor(CONTRADICTION));
  assert.equal(done.requests.length, 1);
  assert.equal(done.requests[0].path, `/particles/${THIS}/supersede`);
});
