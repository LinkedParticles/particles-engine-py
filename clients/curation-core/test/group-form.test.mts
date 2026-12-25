/*
 * The merge form offers each linked set as one choice (the owner's live run,
 * 2026-11-26: a group's 20 already-linked beliefs were listed first, one box
 * each, and checking them alone merged nothing).
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  type CurationCard,
  GROUP_MERGE_NEEDS_TWO,
  GROUP_SPLIT_NEEDS_REST,
  cardView,
  gestureLabel,
  groupOptions,
  linkedSetText,
  perform,
} from "../src/index.ts";
import { engineFor, loadCards, recordingClient } from "./harness.mts";

const GROUP = loadCards().find((c) => c.kind === "duplicate_group") as CurationCard;
const id = (n: number) => `00000000-0000-4000-8000-0000000000${n}`;

test("a linked set is one option, worded by its first member", () => {
  const options = groupOptions(GROUP);
  assert.deepEqual(
    options.map((o) => o.value),
    [id(60), id(61), id(63)],
  );
  assert.equal(options[1].label, "The repo is located at /src/example.");
  assert.equal(options[1].detail, `${id(61).slice(0, 8)} · ${linkedSetText(2)}`);
  assert.doesNotMatch(options[0].detail ?? "", /linked/);
});

test("a merge with one option checked is not sent", async () => {
  const one = await runWith(GROUP, id(61));
  assert.equal(one.notice, GROUP_MERGE_NEEDS_TWO);
  assert.equal(one.requests.filter((r) => r.path === "/curation/duplicate-group").length, 0);
});

/*
 * A split names one side and the engine refuses one that names every member
 * (the owner's run, 2026-12-07: on a two-belief card the form read as if
 * both should be checked).
 */
test("a split with every option checked is not sent", async () => {
  const every = groupOptions(GROUP).map((o) => o.value).join(",");
  const all = await runWith(GROUP, every, "split");
  assert.equal(all.notice, GROUP_SPLIT_NEEDS_REST);
  assert.equal(all.requests.filter((r) => r.path === "/curation/duplicate-group").length, 0);
  const one = await runWith(GROUP, id(63), "split");
  assert.equal(one.notice, undefined);
  assert.equal(one.requests.filter((r) => r.path === "/curation/duplicate-group").length, 1);
});

test("dismiss on a duplicates card reads as the ruling it records", () => {
  assert.equal(gestureLabel("dismiss", "duplicate_group"), "Not duplicates");
  assert.equal(gestureLabel("dismiss", "duplicate_pair"), "Not duplicates");
  assert.equal(gestureLabel("dismiss", "uncited_url"), "Dismiss");
});

/*
 * On two claims a split records what Not duplicates records, so the card
 * offers one button for that ruling (the owner, 2026-12-07).
 */
test("a duplicates card of two claims offers no split", () => {
  const gestures = (card: CurationCard) => cardView(card, { readOnly: false }).actions.map((a) => a.gesture);
  assert.ok(gestures(GROUP).includes("split"), "the fixture group has three claims");
  const two = { ...GROUP, particle_ids: GROUP.particle_ids?.slice(0, 3) };
  assert.equal(groupOptions(two).length, 2);
  assert.ok(!gestures(two).includes("split"));
  assert.ok(gestures(two).includes("dismiss"));
});

async function runWith(card: CurationCard, members: string, gesture: "merge" | "split" = "merge") {
  const trace = { forms: [] as unknown[], requests: [] as { path: string }[], notice: undefined as string | undefined };
  const result = await perform(gesture, card, {
    client: recordingClient(trace as never, engineFor(card)),
    ask: async () => ({ members }),
    reviewerId: "reviewer-1",
  });
  trace.notice = result.notice;
  return trace;
}
