/*
 * A demotion card records a ruling on a replacement: affirm says
 * the replacement was right, dismiss that both claims hold, restore that it
 * was wrong. Its buttons and boxes say so (the owner's live run, 2026-11-07:
 * "Still true" read as the opposite ruling), and it shows the retirement's
 * own record under the two claims (the owner's live run, 2026-12-02: a wrong
 * retirement with no way to say so and no ids to trace it by).
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  type CurationCard,
  RETIREMENT_DETAILS_SUMMARY,
  cardView,
  particleLinkLabel,
  textParts,
} from "../src/index.ts";
import { engineFor, loadCards, run } from "./harness.mts";

const DEMOTION = loadCards().find((c) => c.kind === "demotion") as CurationCard;

test("a demotion card's buttons name the ruling each records", () => {
  const view = cardView(DEMOTION, { readOnly: false });
  const byGesture = Object.fromEntries(view.actions.map((a) => [a.gesture, a.label]));
  assert.equal(byGesture.affirm, "Replacement is right");
  assert.equal(byGesture.dismiss, "Both hold");
  assert.equal(byGesture.restore, "Replacement is wrong");
  const help = Object.fromEntries(view.help.map((h) => [h.label, h.hint]));
  assert.match(help["Replacement is right"], /^The replacement was right\./);
  assert.match(help["Both hold"], /^Both claims hold\..*stays retired/);
  assert.match(help["Replacement is wrong"], /^The retirement was wrong\..*replacement is retracted/);
});

test("its two boxes say which is retired and which replaced it", () => {
  const view = cardView(DEMOTION, { readOnly: false });
  const order = view.refs.map((r) => (r.type === "side" ? r.label : r.type === "brief" ? r.brief.particleId : r.type));
  assert.deepEqual(order.slice(0, 4), ["Retired", DEMOTION.particle_ids![0], "Replacement", DEMOTION.particle_ids![1]]);
});

test("the retirement's record follows the two claims, folded, as the engine words it", () => {
  const view = cardView(DEMOTION, { readOnly: false });
  // The owner's live run, 2026-12-03: five lines of record on every card
  // were noise for the one card in many that needs them.
  const folds = view.refs.flatMap((r) => (r.type === "details" ? [r] : []));
  assert.equal(folds.length, 1);
  assert.equal(folds[0].summary, RETIREMENT_DETAILS_SUMMARY);
  assert.deepEqual(
    folds[0].lines.map((line) => line.map((p) => p.text).join("")),
    DEMOTION.demotion!.notes,
  );
  assert.equal(view.refs.filter((r) => r.type === "note").length, 0);
  // An engine that sends no record draws none.
  const bare = cardView({ ...DEMOTION, demotion: null }, { readOnly: false });
  assert.equal(bare.refs.filter((r) => r.type === "details").length, 0);
});

test("each id the record names is a link to that claim, and so is each box", () => {
  // The owner's live run, 2026-12-03: an id nobody could follow was a dead end.
  const view = cardView(DEMOTION, { readOnly: false });
  const [retired, replacement] = DEMOTION.particle_ids!;
  const fold = view.refs.find((r) => r.type === "details");
  const linked = fold?.type === "details" ? fold.lines.flat().filter((p) => p.particleId) : [];
  assert.deepEqual(
    linked.map((p) => [p.text, p.particleId]),
    [
      [retired, retired],
      [replacement, replacement],
    ],
  );
  // The event's id opens nothing, so it stays text.
  const event = DEMOTION.demotion!.event_id!;
  assert.ok(fold?.type === "details" && fold.lines.flat().some((p) => !p.particleId && p.text.includes(event)));
  const boxes = view.refs.flatMap((r) => (r.type === "brief" ? [r.brief] : []));
  assert.deepEqual(
    boxes.map((b) => [b.particleId, b.linkLabel]),
    [
      [retired, particleLinkLabel(retired)],
      [replacement, particleLinkLabel(replacement)],
    ],
  );
  assert.equal(particleLinkLabel("72ab885e-32c1-4b6b-bda3-8153bf1888c7"), "particle 72ab885e →");
});

test("a line is cut at the ids it names, in order, and at nothing else", () => {
  assert.deepEqual(textParts("Retired claim aa, replaced by bb.", ["bb", "aa"]), [
    { text: "Retired claim " },
    { text: "aa", particleId: "aa" },
    { text: ", replaced by " },
    { text: "bb", particleId: "bb" },
    { text: "." },
  ]);
  assert.deepEqual(textParts("No id here.", ["aa", ""]), [{ text: "No id here." }]);
  assert.deepEqual(textParts("aa", ["aa"]), [{ text: "aa", particleId: "aa" }]);
});

test("the card does not repeat above its boxes what the boxes say", () => {
  // The engine's diagnostic quotes both claims and the reason, which the two
  // boxes show (the owner's live run, 2026-12-03).
  const view = cardView(
    { ...DEMOTION, diagnostic: "“Old.” was retired (SUPERSEDED_BY_UPDATE) in favour of “New.”" },
    { readOnly: false },
  );
  assert.equal(view.diagnostic, "");
  // With no boxes to read the claims from, the diagnostic is all there is.
  const unbriefed = cardView({ ...DEMOTION, particles: [], diagnostic: "Old was retired." }, { readOnly: false });
  assert.equal(unbriefed.diagnostic, "Old was retired.");
});

test("the reason line does not claim the replacement shares the retired claim's source", () => {
  const view = cardView(DEMOTION, { readOnly: false });
  const retired = view.refs.find((r) => r.type === "brief");
  assert.equal(retired?.type === "brief" && retired.brief.reason, "A claim from a later-dated source replaced it.");
});

test("restore asks first, then restores the retired claim and rules the replacement wrong", async () => {
  const done = await run("restore", DEMOTION, engineFor(DEMOTION));
  assert.equal(done.forms.length, 1);
  assert.equal(done.forms[0].confirmLabel, "Restore");
  assert.deepEqual(done.requests, [
    { method: "POST", path: `/particles/${DEMOTION.particle_ids![0]}/restore`, body: { replacement: "wrong" } },
  ]);
  assert.equal(done.resolved, true);

  const cancelled = await run("restore", DEMOTION, engineFor(DEMOTION), "cancel");
  assert.deepEqual(cancelled.requests, []);
  assert.equal(cancelled.resolved, false);
});
