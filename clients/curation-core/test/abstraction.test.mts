/*
 * A proposed generalization: accept and reject each send one
 * request, accept asks nothing, reject asks for an optional reason, and a
 * swipe never accepts, because accepting asserts a new belief.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  ABSTRACTION_ROUTE_MISSING_NOTICE,
  type CurationCard,
  type Form,
  CurationClient,
  cardView,
  gestureAvailability,
  perform,
  swipeGesture,
} from "../src/index.ts";
import { engineFor, loadCards, run } from "./harness.mts";

const CARD = loadCards().find((c) => c.kind === "proposed_abstraction") as CurationCard;
const PATH = "/curation/abstraction";

test("accept and reject are offered enabled, and Snooze stays the swipe", () => {
  const view = cardView(CARD, { readOnly: false });
  const byGesture = Object.fromEntries(view.actions.map((a) => [a.gesture, a]));
  assert.equal(byGesture.accept.enabled, true);
  assert.equal(byGesture.accept.label, "Accept");
  assert.equal(byGesture.reject.enabled, true);
  assert.equal(byGesture.reject.label, "Reject");
  assert.equal(byGesture.accept.primary, false);
  assert.equal(swipeGesture(CARD, "right", false), "snooze");
});

test("accept asks nothing and sends the card's key", async () => {
  const trace = await run("accept", structuredClone(CARD), engineFor(CARD));
  assert.deepEqual(trace.forms, []);
  assert.deepEqual(trace.requests, [{ method: "POST", path: PATH, body: { card_key: CARD.key, gesture: "accept" } }]);
  assert.equal(trace.resolved, true);
});

test("reject sends the reason the operator gave", async () => {
  const trace = await run("reject", structuredClone(CARD), engineFor(CARD));
  assert.equal(trace.forms.length, 1);
  assert.deepEqual(trace.requests, [
    { method: "POST", path: PATH, body: { card_key: CARD.key, gesture: "reject", reason: "scripted reason" } },
  ]);
  assert.equal(trace.resolved, true);
});

test("reject with no reason sends none, and a cancelled reject sends nothing", async () => {
  const sent: unknown[] = [];
  const client = new CurationClient({
    transport: async (req) => {
      sent.push(req.body);
      return { status: 200, body: {} };
    },
    facts: () => ({ hasToken: true, baseUrl: "http://engine.test" }),
    depositedBy: "test",
  });
  const blank = async (_form: Form) => ({ reason: "  " });
  const done = await perform("reject", structuredClone(CARD), { client, ask: blank, reviewerId: "r" });
  assert.equal(done.resolved, true);
  assert.deepEqual(sent, [{ card_key: CARD.key, gesture: "reject" }]);

  const cancelled = await run("reject", structuredClone(CARD), engineFor(CARD), "cancel");
  assert.deepEqual(cancelled.requests, []);
  assert.equal(cancelled.resolved, false);
});

test("a refused ruling is thrown, and the card stays", async () => {
  const stale = { detail: "1 premise(s) of candidate 'candidate' are no longer ACTIVE; the candidate is stale." };
  const trace = await run("accept", structuredClone(CARD), () => ({ status: 400, body: stale }));
  assert.notEqual(trace.error, undefined);
  assert.equal(trace.resolved, undefined);
});

test("an engine without the route leaves the card with a notice", async () => {
  const trace = await run("accept", structuredClone(CARD), () => ({ status: 404, body: { detail: "Not Found" } }));
  assert.equal(trace.error, undefined);
  assert.equal(trace.resolved, false);
  assert.equal(trace.notice, ABSTRACTION_ROUTE_MISSING_NOTICE);
});

test("accept and reject on any other card kind are an unknown gesture", async () => {
  assert.equal(gestureAvailability("accept", "stale").kind, "deferred");
  assert.equal(gestureAvailability("reject", "no_subject").kind, "deferred");
  const other = { ...structuredClone(CARD), kind: "stale" } as CurationCard;
  const trace = await run("reject", other, engineFor(other));
  assert.deepEqual(trace.requests, []);
  assert.equal(trace.resolved, false);
});
