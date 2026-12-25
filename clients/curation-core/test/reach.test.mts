/*
 * The reach rule's words: under it the queue offers only awake
 * cards, so the header names the awake backlog beside the open count, one
 * line accounts for the dormant cards, and a toggle lists them.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  type CurationQueueResponse,
  type Transport,
  CurationClient,
  backlogOf,
  dormantUnavailable,
  emptyText,
  queueHeader,
  reachNotAppliedText,
  reachText,
  reachView,
} from "../src/index.ts";

const APPLIED: CurationQueueResponse = {
  cards: [],
  count: 0,
  open_count: 6675,
  reach: { applied: true, awake: 89, dormant: 6586, window_days: 90 },
};
const OFF: CurationQueueResponse = {
  cards: [],
  count: 0,
  open_count: 154,
  reach: { applied: false, awake: 154, dormant: 0, window_days: 90, reason: "disabled" },
};

test("without the rule the queue reads as it always has", () => {
  assert.equal(reachView(OFF, false), null);
  assert.equal(backlogOf(OFF, 7, false), 154);
  assert.equal(queueHeader(7, 154, null), queueHeader(7, 154));
  assert.equal(emptyText(5, null), emptyText(5));
  assert.equal(reachText(null), null);
  assert.equal(reachNotAppliedText(OFF), null);
  // An engine older than the rule sends no block at all.
  assert.equal(reachView({ cards: [], count: 0, open_count: 3 }, false), null);
  assert.equal(backlogOf({ cards: [], count: 0, open_count: 3 }, 1, false), 3);
});

test("under the rule the header counts the awake cards beside the open ones", () => {
  const view = reachView(APPLIED, false);
  assert.deepEqual(view, { open: 6675, dormant: 6586, windowDays: 90, listingDormant: false });
  assert.equal(backlogOf(APPLIED, 7, false), 89);
  assert.equal(queueHeader(7, 89, view), "Top 7 of 89 awake cards (6,675 open), by leverage");
  assert.equal(queueHeader(3, 3, view), "3 awake cards (6,675 open)");
  assert.equal(
    reachText(view),
    "6,586 cards dormant: no session was shown, served or used their beliefs in the last 90 days.",
  );
});

test("when the awake cards run out, the queue says how many are dormant", () => {
  const view = reachView(APPLIED, false);
  assert.equal(emptyText(0, view), "No awake cards left. 6,586 cards remain dormant.");
  assert.match(emptyText(4, view), /^Batch done\. 4 more awake/);
  const none = reachView({ ...APPLIED, reach: { applied: true, awake: 0, dormant: 0 } }, false);
  assert.equal(emptyText(0, none), "Queue clear. Nothing to curate right now.");
  assert.equal(reachText(none), null);
});

test("listing the dormant cards counts them, and asks the engine for them", async () => {
  const view = reachView(APPLIED, true);
  assert.equal(backlogOf(APPLIED, 7, true), 6586);
  assert.equal(queueHeader(7, 6586, view), "Top 7 of 6,586 dormant cards (6,675 open), by leverage");
  assert.match(reachText(view) ?? "", /^Dormant cards: no session/);
  assert.equal(emptyText(0, view), "No dormant cards. Every open card is awake.");

  const paths: string[] = [];
  const transport: Transport = async (req) => {
    paths.push(req.path);
    return { status: 200, body: APPLIED };
  };
  const client = new CurationClient({
    transport,
    facts: () => ({ hasToken: true, baseUrl: "http://127.0.0.1:8000" }),
    depositedBy: "test",
  });
  await client.curation({ dormant: true });
  await client.curation({});
  assert.deepEqual(paths, ["/curation?dormant=true", "/curation"]);
});

test("a rule that is on but could not run says why", () => {
  const noEvidence = { ...OFF, reach: { applied: false, reason: "no_evidence" as const } };
  assert.match(reachNotAppliedText(noEvidence) ?? "", /no session exposure and no use/);
  const old = { ...OFF, reach: { applied: false, reason: "collection_predates_reach" as const } };
  assert.match(reachNotAppliedText(old) ?? "", /built before the rule/);
});

test("a dormant listing from a queue the rule did not divide is dropped", () => {
  assert.equal(dormantUnavailable(OFF, true), true);
  assert.equal(dormantUnavailable(OFF, false), false);
  assert.equal(dormantUnavailable(APPLIED, true), false);
});
