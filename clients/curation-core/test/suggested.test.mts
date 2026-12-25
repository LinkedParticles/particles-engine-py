/*
 * A recovered subject name as a suggestion on the belief's own row:
 * the line, the accept, and what a refused accept redraws.
 */
import assert from "node:assert/strict";
import { test } from "node:test";
import {
  type CurationCard,
  SUGGESTION_GONE_NOTICE,
  SUGGESTION_MOVED_NOTICE,
  acceptedNotice,
  swipeGesture,
  type SuggestedSubject,
  afterMemberAction,
  cardView,
  changesCard,
  memberCard,
  perform,
  suggestedText,
  withSuggestion,
} from "../src/index.ts";
import { engineFor, fullCard, loadCards, recordingClient, type Respond, type Trace } from "./harness.mts";

const source = loadCards().find((c) => c.fixture === "10-subjectless_source") as CurationCard;
const lone = loadCards().find((c) => c.fixture === "27-no_subject") as CurationCard;

async function accept(card: CurationCard, respond: Respond) {
  const trace: Trace = { forms: [], requests: [] };
  const result = await perform("accept-subject", card, {
    client: recordingClient(trace, respond),
    ask: async () => null,
    reviewerId: "reviewer-1",
  });
  return { trace, result };
}

function briefs(card: CurationCard, opts = {}) {
  return cardView(card, { readOnly: false, ...opts }).refs.flatMap((r) => (r.type === "brief" ? [r] : []));
}

test("the line names the subject, its kind in a plain word and its project", () => {
  const s: SuggestedSubject = {
    name: "inspect.py",
    token_class: "filename",
    class_label: "file",
    project: "particles-engine-py",
    namespace_key: "-src-particles-engine-py",
    subject_id: "s-1",
  };
  assert.equal(suggestedText(s), "Suggested subject: `inspect.py` (file, in particles-engine-py)");
  assert.equal(
    suggestedText({ ...s, name: "scripts/pregen.py", subject_id: null }),
    "Suggested subject: `scripts/pregen.py` (file, in particles-engine-py; new)",
  );
});

test("a member with a suggestion shows it and offers Link suggested first", () => {
  // The others are drawn only once their line is opened.
  assert.equal(briefs(source).length, 2);
  const [first, second, third] = briefs(fullCard(source), { others: true });
  assert.deepEqual(first.brief.suggested, ["Suggested subject: `operator-guide.md` (file, in example-project)"]);
  assert.equal(second.brief.suggested?.length, 2);
  assert.deepEqual(first.actions?.map((a) => a.label), ["Link suggested", "Assign subject", "Edit", "Retract"]);
  assert.equal(first.actions?.[0].hint, "Attach the suggested subject. Nothing else changes.");
  assert.equal(third.brief.suggested, undefined);
  assert.deepEqual(third.actions?.map((a) => a.gesture), ["assign-subject", "supersede", "retract"]);
});

test("a lone card leads with the accept, and a swipe still opens the Assign form", () => {
  const view = cardView(lone, { readOnly: false });
  assert.equal(view.actions[0].gesture, "accept-subject");
  // The accept writes at once, so it is never what a swipe stands for.
  assert.equal(view.actions[0].primary, false);
  assert.equal(swipeGesture(lone, "right", false), "assign-subject");
});

test("an accept on a card of its own says how to undo it", () => {
  assert.equal(
    acceptedNotice("00000000-0000-4000-8000-000000000090", { subject: "scripts/pregen.py", eventId: "ev-1" }),
    "Linked to scripts/pregen.py. Undo: particles particle undo-subject 00000000 ev-1",
  );
});

test("accepting sends what the brief showed and leaves Change subject and Undo", async () => {
  const brief = (source.particles ?? [])[0];
  const { trace, result } = await accept(memberCard(source, brief), engineFor(source));
  assert.deepEqual(trace.requests, [
    {
      method: "POST",
      path: `/particles/${brief.particle_id}/subjects/accept`,
      body: { shown: [{ name: "operator-guide.md", token_class: "filename", namespace_key: "-notes-example-project" }] },
    },
  ]);
  assert.equal(trace.forms.length, 0);
  assert.equal(result.resolved, true);
  const after = afterMemberAction(source, brief.particle_id, result, {});
  assert.equal(after.card.particle_ids?.length, source.particle_ids?.length);
  const row = briefs(after.card, { assigned: after.assigned })[0];
  assert.equal(row.assigned, "Subject assigned: operator-guide.md");
  assert.deepEqual(row.actions?.map((a) => a.label), ["Change subject", "Undo"]);
  assert.equal(after.assigned[brief.particle_id].eventId, "event-accept-1");
});

test("accepting several subjects leaves Undo alone", async () => {
  const brief = (source.particles ?? [])[1];
  const two: Respond = () => ({ status: 200, body: { particle_id: "p", event_id: "e-2", subject_ids: ["a", "b"], subjects: [] } });
  const { trace, result } = await accept(memberCard(source, brief), two);
  assert.equal((trace.requests[0].body as { shown: unknown[] }).shown.length, 2);
  const after = afterMemberAction(source, brief.particle_id, result, {});
  const row = briefs(after.card, { assigned: after.assigned })[1];
  assert.equal(row.assigned, "Subject assigned: scripts/pregen.py, particles lint");
  assert.deepEqual(row.actions?.map((a) => a.gesture), ["undo-subject"]);
});

test("a refused accept redraws the belief with the current suggestion", async () => {
  const brief = (source.particles ?? [])[0];
  const current: SuggestedSubject[] = [
    { name: "README.md", token_class: "filename", class_label: "file", project: "example-project", namespace_key: "-notes-example-project", subject_id: null },
  ];
  const moved: Respond = () => ({ status: 409, body: { detail: "changed", suggested_subjects: current } });
  const { result } = await accept(memberCard(source, brief), moved);
  assert.equal(result.resolved, false);
  assert.equal(result.notice, SUGGESTION_MOVED_NOTICE);
  assert.equal(changesCard(result), true);
  const after = afterMemberAction(source, brief.particle_id, result, {});
  assert.equal(after.empty, false);
  assert.deepEqual(briefs(after.card)[0].brief.suggested, ["Suggested subject: `README.md` (file, in example-project; new)"]);
  assert.deepEqual(after.assigned, {});
});

test("a refused accept with no suggestion left removes the belief from a source card", async () => {
  const brief = (source.particles ?? [])[0];
  const gone: Respond = () => ({ status: 409, body: { detail: "linked", suggested_subjects: [] } });
  const { result } = await accept(memberCard(source, brief), gone);
  assert.equal(result.notice, SUGGESTION_GONE_NOTICE);
  const after = afterMemberAction(source, brief.particle_id, result, {});
  assert.equal(after.card.particle_ids?.includes(brief.particle_id), false);
  assert.equal(after.empty, false);
});

test("a lone card with no suggestion left stops offering the accept", () => {
  const next = withSuggestion(lone, (lone.particle_ids ?? [])[0], []);
  assert.equal(next.suggested_gestures?.includes("accept-subject"), false);
  assert.equal(cardView(next, { readOnly: false }).refs.flatMap((r) => (r.type === "brief" ? [r.brief.suggested] : []))[0], undefined);
});

test("any other failure of the accept is thrown, not redrawn", async () => {
  const brief = (source.particles ?? [])[0];
  await assert.rejects(accept(memberCard(source, brief), () => ({ status: 500, body: {} })));
});

test("an older engine's batch card draws, with its relink disabled", () => {
  const old = loadCards().find((c) => c.fixture === "09-gated_subjects") as CurationCard;
  const relink = cardView(old, { readOnly: false }).actions.find((a) => a.gesture === "relink");
  assert.equal(relink?.enabled, false);
});
