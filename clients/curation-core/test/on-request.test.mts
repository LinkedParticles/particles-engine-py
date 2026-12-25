/*
 * The cards the queue lists only on request. A claim the engine retired as
 * replaced is already retired, so its card asks for a label and not a
 * decision: the queue leaves the kind out, one line says how many there are,
 * and the kind filter lists them.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  type CurationQueueResponse,
  KIND_FILTER,
  kindFilterLabel,
  onRequestText,
} from "../src/index.ts";

const base: CurationQueueResponse = { cards: [], count: 0, open_count: 0 };

test("a queue that leaves nothing out says nothing", () => {
  assert.equal(onRequestText(base), null);
  assert.equal(onRequestText({ ...base, on_request: {} }), null);
  assert.equal(onRequestText({ ...base, on_request: { demotion: 0 } }), null);
});

test("the line counts the cards and points at the filter", () => {
  assert.equal(
    onRequestText({ ...base, on_request: { demotion: 320 } }),
    "320 “retired as replaced” cards are listed only on request: the engine has already " +
      "acted, and a ruling records whether it was right. Choose the kind in the filter to list them.",
  );
  assert.match(
    onRequestText({ ...base, on_request: { demotion: 1 } }) ?? "",
    /^1 “retired as replaced” card is listed only on request/,
  );
});

test("a kind this client does not know is named as the engine names it", () => {
  const line = onRequestText({ ...base, on_request: { some_new_kind: 2 } }) ?? "";
  assert.match(line, /^2 “some new kind” cards are listed only on request/);
  // The filter does not offer it, so the line does not point there.
  assert.doesNotMatch(line, /in the filter/);
});

test("the filter offers the kind, under the card's own title", () => {
  assert.ok(KIND_FILTER.includes("demotion"));
  assert.equal(kindFilterLabel("demotion"), "retired as replaced");
  assert.equal(kindFilterLabel("failed_snapshots"), "failed snapshots");
  assert.equal(kindFilterLabel(""), "All kinds");
});
