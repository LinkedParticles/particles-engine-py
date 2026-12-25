/*
 * A required field left empty keeps its form open (the owner's run,
 * 2026-12-13: a retire with no reason closed the form, discarded the checked
 * beliefs, and said why in a notice out of view).
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  type CurationCard,
  type Form,
  RETIRE_DEFAULT_REASON,
  REQUIRED_CHOICE,
  RETIRE_NEEDS_REASON,
  missingRequired,
  perform,
  requiredText,
} from "../src/index.ts";

const CARD = {
  key: "unexamined_reliance:00000000-0000-4000-8000-000000000001",
  kind: "unexamined_reliance",
  particle_ids: ["00000000-0000-4000-8000-000000000001"],
  particles: [{ particle_id: "00000000-0000-4000-8000-000000000001", content: "A claim.", exposure_sessions: 3 }],
} as unknown as CurationCard;

test("the retire form starts with a reason, and marks it required", async () => {
  const forms: Form[] = [];
  const result = await perform("retire", CARD, {
    client: {} as never,
    ask: async (form) => {
      forms.push(form);
      return { members: CARD.particle_ids![0], reason: " " };
    },
    reviewerId: "reviewer-1",
  });
  const reason = forms[0].fields?.find((f) => f.name === "reason");
  assert.equal(reason?.required, true);
  // It starts filled, so a retire needs no typing.
  assert.equal(reason?.value, RETIRE_DEFAULT_REASON);
  assert.deepEqual(missingRequired(forms[0], { members: "x", reason: " " }), ["reason"]);
  assert.deepEqual(missingRequired(forms[0], { members: "x", reason: "noise" }), []);
  // A client that ignores `required` still sends nothing.
  assert.equal(result.notice, RETIRE_NEEDS_REASON);
  assert.equal(result.resolved, false);
});

test("a form with no required field misses nothing", () => {
  assert.deepEqual(missingRequired({ title: "t", fields: [{ name: "a", label: "A", type: "text" }] }, {}), []);
});

test("a typed reason replaces the one the form starts with", async () => {
  const sent: { body?: unknown }[] = [];
  const result = await perform("retire", CARD, {
    client: {
      unexamined: async (body: { gesture: string }) => {
        sent.push({ body });
        return body.gesture === "preview" ? { preview: [] } : {};
      },
    } as never,
    ask: async (form) => {
      const typed: Record<string, string> = { members: CARD.particle_ids![0], reason: "session noise" };
      return form.fields?.length ? typed : {};
    },
    reviewerId: "reviewer-1",
  });
  assert.equal(result.resolved, true);
  assert.equal((sent[1].body as { reason: string }).reason, "session noise");
});

test("the members list is required, and says so in its own words", async () => {
  const forms: Form[] = [];
  await perform("affirm", CARD, { client: {} as never, ask: async (f) => (forms.push(f), null), reviewerId: "r" });
  const members = forms[0].fields![0];
  assert.equal(members.required, true);
  assert.deepEqual(missingRequired(forms[0], { members: "" }), ["members"]);
  assert.equal(requiredText(members), REQUIRED_CHOICE);
});
