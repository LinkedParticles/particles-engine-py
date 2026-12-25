/*
 * A subjectless card drawn by the beliefs the engine has a suggestion for:
 * the others under one line, the row's subject buttons, and the
 * line for the cards that have no suggestion at all.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  type CurationCard,
  type CurationQueueResponse,
  CurationClient,
  afterMemberAction,
  cardView,
  fetchNearby,
  foldsOthers,
  nearbyReason,
  nearbySubjects,
  nearbyWanted,
  needsFullCard,
  onRequestLines,
  otherIds,
  sessionBoundText,
  subjectlessOnRequestText,
  suggestedIds,
  swipeGesture,
} from "../src/index.ts";
import { fullCard, loadCards, nearbyFor } from "./harness.mts";

const suggested = loadCards().find((c) => c.fixture === "10-subjectless_source") as CurationCard;
const plain = loadCards().find((c) => c.fixture === "28-subjectless_source") as CurationCard;
const base: CurationQueueResponse = { cards: [], count: 0, open_count: 0 };

test("a card with a suggested belief folds the others; a card with none does not", () => {
  assert.equal(foldsOthers(suggested), true);
  assert.equal(foldsOthers(plain), false);
  assert.equal(suggestedIds(suggested).length, 2);
  assert.equal(otherIds(suggested).length, 5);
  assert.equal(needsFullCard(suggested), true);
  assert.equal(needsFullCard(fullCard(suggested)), false);
});

test("the default view offers snooze alone, and no swipe rules on the card", () => {
  const view = cardView(suggested, { readOnly: false });
  assert.deepEqual(view.actions.map((a) => a.gesture), ["snooze"]);
  assert.equal(view.actions.some((a) => a.primary), false);
  assert.equal(swipeGesture(suggested, "right", false), null);
  assert.equal(swipeGesture(suggested, "left", false), "snooze");
  // The card with no suggestion keeps the gestures it had.
  assert.deepEqual(cardView(plain, { readOnly: false }).actions.map((a) => a.gesture), ["dismiss", "snooze"]);
});

test("the others sit under their line, after the suggested rows", () => {
  const types = (others: boolean) =>
    cardView(fullCard(suggested), { readOnly: false, others }).refs.map((r) => r.type);
  assert.deepEqual(types(false), ["brief", "brief", "others"]);
  assert.deepEqual(types(true), ["brief", "brief", "others", "brief", "brief", "brief", "brief", "brief"]);
});

test("once every suggested belief is assigned the folded card is done", () => {
  const mark = { subject: "operator-guide.md", subjectId: "s-1", eventId: "e-1" };
  const assigned = Object.fromEntries(suggestedIds(suggested).map((id) => [id, mark]));
  const next = (others: boolean) =>
    cardView(fullCard(suggested), { readOnly: false, assigned, others }).actions.some((a) => a.label === "Next card");
  assert.equal(next(false), true);
  // With the others open the card still has beliefs waiting.
  assert.equal(next(true), false);
});

test("a row asks for nearby subjects once, and a card that takes none asks for nothing", () => {
  const view = cardView(suggested, { readOnly: false });
  assert.deepEqual(nearbyWanted(view), suggestedIds(suggested));
  assert.deepEqual(nearbyWanted(view, nearbyFor(suggested)), []);
  const stale = loadCards().find((c) => c.kind === "stale") as CurationCard;
  assert.deepEqual(nearbyWanted(cardView(stale, { readOnly: false })), []);
  assert.deepEqual(nearbyWanted(cardView(suggested, { readOnly: true })), []);
});

test("a nearby subject says why, never repeats the row's own suggestion, and stops at three", () => {
  assert.equal(nearbyReason(true, 0), "Named in the claim");
  assert.equal(nearbyReason(false, 1), "On 1 similar claim");
  assert.equal(nearbyReason(true, 7), "Named in the claim, on 7 similar claims");
  const item = (id: string, name: string) => ({
    subject: { id, canonical_name: name },
    named: false,
    neighbours: 2,
  });
  const found = ["a", "b", "c", "d", "e"].map((id) => item(id, `subject ${id}`)) as never[];
  const own = [{ name: "subject b", token_class: "filename", class_label: "file", subject_id: "b" }] as never[];
  assert.deepEqual(nearbySubjects(found, own).map((n) => n.subjectId), ["a", "c", "d"]);
  assert.equal(nearbySubjects(found)[0].label, "On 2 similar claims: `subject a`");
});

test("a failed fetch leaves the row with no buttons", async () => {
  const facts = () => ({ hasToken: true, baseUrl: "http://engine.test" });
  const failing = new CurationClient({
    transport: async () => {
      throw new Error("offline");
    },
    facts,
    depositedBy: "web-ui",
  });
  assert.deepEqual(await fetchNearby(failing, "p-1"), []);
  const refused = new CurationClient({
    transport: async () => ({ status: 404, body: { detail: "Not Found" } }),
    facts,
    depositedBy: "web-ui",
  });
  assert.deepEqual(await fetchNearby(refused, "p-1"), []);
  // A row whose fetch answered nothing is still drawn, with its own actions.
  const view = cardView(suggested, { readOnly: false, nearby: { [suggestedIds(suggested)[0]]: [] } });
  const row = view.refs.find((r) => r.type === "brief");
  assert.ok(row && row.type === "brief");
  assert.deepEqual(row.subjects ?? [], []);
  assert.ok((row.actions ?? []).some((a) => a.gesture === "assign-subject"));
});

test("the subjectless cards left out have one line of their own", () => {
  assert.equal(subjectlessOnRequestText(base), null);
  assert.equal(
    subjectlessOnRequestText({ ...base, on_request: { subjectless_source: 1 } }),
    "1 card of claims with no subject and no suggestion is listed only on request. Choose the kind in the filter to list them.",
  );
  const lines = onRequestLines({ ...base, on_request: { demotion: 3, subjectless_source: 40, no_subject: 2 } });
  assert.equal(lines.length, 2);
  assert.match(lines[0], /^3 “retired as replaced” cards/);
  assert.match(lines[1], /^42 cards of claims with no subject and no suggestion are listed only on request\./);
});

test("the claims left off every card as session-bound have one line of their own", () => {
  assert.equal(sessionBoundText(base), null);
  assert.equal(sessionBoundText({ ...base, session_bound: 0 }), null);
  assert.equal(
    sessionBoundText({ ...base, session_bound: 1 }),
    "1 claim that reports only its session's moment is not asked for a subject.",
  );
  const lines = onRequestLines({ ...base, on_request: { subjectless_source: 40 }, session_bound: 1651 });
  assert.equal(lines.length, 2);
  assert.equal(lines[1], "1,651 claims that report only their session's moment are not asked for a subject.");
});

test("a card whose last drawn belief is retracted is left, though it names others", () => {
  const one = structuredClone(suggested);
  const [keep, drop] = suggestedIds(one);
  // Retract one suggested belief: the other is still drawn, so the card stays.
  const first = afterMemberAction(one, drop, { resolved: true }, {});
  assert.equal(first.empty, false);
  // Retract the last: the card holds five more ids and no brief to draw them by.
  const second = afterMemberAction(first.card, keep, { resolved: true }, {});
  assert.equal((second.card.particle_ids ?? []).length, 5);
  assert.equal(second.empty, true);
  // With the others open every belief is briefed, and the card stays for them.
  const open = afterMemberAction(afterMemberAction(fullCard(suggested), drop, { resolved: true }, {}).card, keep, { resolved: true }, {});
  assert.equal(open.empty, false);
});
