/*
 * A ruling on some of an unexamined card's members leaves the card open.
 * The owner's run, 2026-12-14: each retire or affirm over the
 * five briefed members of a 36-belief card took the card out of the batch,
 * and the next refresh brought it back, so seven cards worked moved the
 * awake count by one.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { ApiError, type CurationCard, changesCard, perform } from "../src/index.ts";

const ids = ["a", "b", "c", "d"].map((c) => `00000000-0000-4000-8000-00000000000${c}`);
const KEY = "unexamined_reliance:entry-1";

function card(members: string[], briefed: number): CurationCard {
  return {
    key: KEY,
    kind: "unexamined_reliance",
    particle_ids: members,
    particles: members.slice(0, briefed).map((id) => ({ particle_id: id, content: `claim ${id}`, exposure_sessions: 12 })),
    suggested_gestures: ["affirm", "retire", "supersede", "retract", "snooze"],
  } as unknown as CurationCard;
}

function engine(after: CurationCard | ApiError, sent: string[]) {
  return {
    unexamined: async (body: { gesture: string }) => {
      sent.push(body.gesture);
      return body.gesture === "preview" ? { preview: [] } : {};
    },
    curationCard: async (key: string) => {
      sent.push(`GET ${key}`);
      if (after instanceof ApiError) throw after;
      return after;
    },
  } as never;
}

const checkFirstTwo = async () => ({ members: `${ids[0]},${ids[1]}`, reason: "not worth keeping" });

test("an affirm over some members keeps the card, drawn as the engine serves it now", async () => {
  const sent: string[] = [];
  const now = card(ids.slice(2), 2);
  const result = await perform("affirm", card(ids, 2), { client: engine(now, sent), ask: checkFirstTwo, reviewerId: "r" });
  assert.equal(result.resolved, false);
  assert.deepEqual(result.card?.particle_ids, ids.slice(2));
  assert.equal(changesCard(result), true);
  assert.deepEqual(sent, ["affirm", `GET ${KEY}`]);
});

test("the card read again is briefed with as many members as the queue showed", async () => {
  const now = card(ids.slice(1), 3);
  const result = await perform("retire", card(ids, 1), {
    client: engine(now, []),
    ask: async () => ({ members: ids[0], reason: "noise" }),
    reviewerId: "r",
  });
  assert.equal(result.resolved, false);
  assert.equal(result.card?.particles?.length, 1);
  assert.equal(result.card?.particles?.[0].particle_id, ids[1]);
});

test("a ruling on the last members resolves the card, with no read", async () => {
  const sent: string[] = [];
  const two = card(ids.slice(0, 2), 2);
  const result = await perform("retire", two, { client: engine(two, sent), ask: checkFirstTwo, reviewerId: "r" });
  assert.equal(result.resolved, true);
  assert.equal(result.card, undefined);
  assert.deepEqual(sent, ["preview", "retire"]);
});

test("a card the engine no longer serves resolves", async () => {
  const result = await perform("affirm", card(ids, 2), {
    client: engine(new ApiError("not-found", "No open card", 404), []),
    ask: checkFirstTwo,
    reviewerId: "r",
  });
  assert.equal(result.resolved, true);
});

test("a failed read keeps the card without the ruled members", async () => {
  const result = await perform("affirm", card(ids, 3), {
    client: engine(new ApiError("network", "down"), []),
    ask: checkFirstTwo,
    reviewerId: "r",
  });
  assert.equal(result.resolved, false);
  assert.deepEqual(result.card?.particle_ids, ids.slice(2));
  assert.deepEqual(
    result.card?.particles?.map((p) => p.particle_id),
    [ids[2]],
  );
});
