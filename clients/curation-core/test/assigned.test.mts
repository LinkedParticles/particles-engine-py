/*
 * A belief of a source card assigned a subject here stays on the card,
 * marked, with Change subject and Undo to correct it; the card
 * offers Next card once every belief on it is assigned (the owner's live run,
 * 2026-11-07). An engine without the change-subject routes answers no event, so its rows
 * keep Edit, the correction they had.
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  type ActionResult,
  type AssignedMark,
  type CurationCard,
  NEXT_CARD,
  SUBJECT_LABEL,
  SUBJECTS_MOVED_NOTICE,
  afterMemberAction,
  cardView,
  memberCard,
  perform,
} from "../src/index.ts";
import { loadCards, recordingClient, type Respond, type Trace } from "./harness.mts";

const SOURCE = loadCards().find((c) => c.kind === "subjectless_source") as CurationCard;
const [FIRST, ...REST] = (SOURCE.particles ?? []).map((p) => p.particle_id);
const PICKED = "11111111-1111-4111-8111-111111111111";
const OTHER = "22222222-2222-4222-8222-222222222222";

/** A mark as an engine with the change-subject routes leaves it after an assign. */
const ASSIGNED: AssignedMark = { subject: "Particles", subjectId: PICKED, eventId: "ev-assign" };
/** A mark as an older engine leaves it: no ids. */
const OLD: AssignedMark = { subject: "Particles" };

function briefsOf(view: ReturnType<typeof cardView>) {
  return view.refs.filter((r) => r.type === "brief");
}

function actionsOf(mark: AssignedMark) {
  const [first] = briefsOf(cardView(SOURCE, { readOnly: false, assigned: { [FIRST]: mark } }));
  return first.type === "brief" ? first.actions?.map((a) => [a.gesture, a.label]) : undefined;
}

test("an assigned belief is marked and offers Change subject and Undo", () => {
  const view = cardView(SOURCE, { readOnly: false, assigned: { [FIRST]: ASSIGNED } });
  const [first, second] = briefsOf(view);
  assert.equal(first.type === "brief" && first.assigned, "Subject assigned: Particles");
  assert.deepEqual(actionsOf(ASSIGNED), [
    ["change-subject", "Change subject"],
    ["undo-subject", "Undo"],
  ]);
  assert.equal(second.type === "brief" && second.assigned, undefined);
  // The fixture's second belief carries a suggested subject.
  assert.deepEqual(second.type === "brief" && second.actions?.map((a) => a.gesture), [
    "accept-subject",
    "assign-subject",
    "supersede",
    "retract",
  ]);
  assert.notEqual(view.actions[0]?.gesture, NEXT_CARD);
});

test("an older engine's assign keeps Edit as the correction", () => {
  assert.deepEqual(actionsOf(OLD), [["supersede", "Edit"]]);
});

test("a changed subject reads as changed", () => {
  const changed: AssignedMark = { subject: "Particles spec", subjectId: OTHER, eventId: "ev-change", changed: true, previous: ASSIGNED };
  const [first] = briefsOf(cardView(SOURCE, { readOnly: false, assigned: { [FIRST]: changed } }));
  assert.equal(first.type === "brief" && first.assigned, "Subject changed: Particles spec");
});

test("read-only still shows the mark, with no action", () => {
  const [first] = briefsOf(cardView(SOURCE, { readOnly: true, assigned: { [FIRST]: ASSIGNED } }));
  assert.equal(first.type === "brief" && first.assigned, "Subject assigned: Particles");
  assert.equal(first.type === "brief" && first.actions, undefined);
});

test("every belief assigned: the card offers Next card, which sends nothing", async () => {
  const card: CurationCard = { ...SOURCE, particle_ids: [FIRST, REST[0]], particles: SOURCE.particles?.slice(0, 2) };
  const view = cardView(card, { readOnly: false, assigned: { [FIRST]: { subject: "A" }, [REST[0]]: { subject: "B" } } });
  assert.deepEqual(view.actions.map((a) => [a.gesture, a.label, a.primary]), [[NEXT_CARD, "Next card", true]]);
  const trace: Trace = { forms: [], requests: [] };
  const done = await perform(NEXT_CARD, card, { client: recordingClient(trace, () => undefined), ask: async () => null, reviewerId: "r" });
  assert.deepEqual(done, { resolved: true });
  assert.deepEqual(trace.requests, []);
});

test("assign reports the name it showed, and the mark from the engine's answer", async () => {
  const brief = SOURCE.particles![0];
  const answered: Respond = (req) =>
    req.path.endsWith("/subjects")
      ? { status: 200, body: { asserted_particle_id: FIRST, verdict: "SUBJECT_ASSIGNED", event_id: "ev-1", subject_id: PICKED } }
      : undefined;
  const cases: [Record<string, string>, Respond, AssignedMark][] = [
    [{ subject: PICKED, [SUBJECT_LABEL("subject")]: "Particles" }, answered, { subject: "Particles", subjectId: PICKED, eventId: "ev-1" }],
    [{ subject: "  Particles core " }, () => undefined, { subject: "Particles core" }],
  ];
  for (const [answer, respond, expected] of cases) {
    const trace: Trace = { forms: [], requests: [] };
    const result = await perform("assign-subject", memberCard(SOURCE, brief), {
      client: recordingClient(trace, respond),
      ask: async () => ({ ...answer }),
      reviewerId: "r",
    });
    assert.equal(result.assigned, expected.subject);
    assert.deepEqual(result.mark, expected);
  }
});

test("Change subject names the link it replaces and records the new mark", async () => {
  const brief = SOURCE.particles![0];
  const trace: Trace = { forms: [], requests: [] };
  const respond: Respond = (req) =>
    req.path.endsWith("/subjects/change")
      ? {
          status: 200,
          body: {
            particle_id: FIRST,
            event_id: "ev-2",
            before: [PICKED],
            after: [OTHER],
            removed_subject_id: PICKED,
            added_subject_id: OTHER,
            added_subject_name: "Particles spec",
            subjectless: false,
          },
        }
      : undefined;
  const result = await perform("change-subject", memberCard(SOURCE, brief), {
    client: recordingClient(trace, respond),
    ask: async (form) => {
      trace.forms.push(form);
      return { subject: OTHER, [SUBJECT_LABEL("subject")]: "Particles spec" };
    },
    reviewerId: "r",
    mark: ASSIGNED,
  });
  assert.equal(trace.forms.at(-1)?.title, "Change subject");
  assert.match(trace.forms.at(-1)?.message ?? "", /Replace Particles on this claim/);
  assert.deepEqual(
    trace.requests.filter((r) => r.method === "POST"),
    [{ method: "POST", path: `/particles/${FIRST}/subjects/change`, body: { from_subject_id: PICKED, to_subject_id: OTHER } }],
  );
  assert.deepEqual(result, {
    resolved: true,
    mark: { subject: "Particles spec", subjectId: OTHER, eventId: "ev-2", changed: true, previous: ASSIGNED },
  });
});

test("Undo names the mark's event and steps back one mark", async () => {
  const brief = SOURCE.particles![0];
  const changed: AssignedMark = { subject: "Particles spec", subjectId: OTHER, eventId: "ev-2", changed: true, previous: ASSIGNED };
  const trace: Trace = { forms: [], requests: [] };
  const ok: Respond = () => ({ status: 200, body: { particle_id: FIRST, event_id: "ev-3", before: [], after: [], subjectless: false } });
  const back = await perform("undo-subject", memberCard(SOURCE, brief), { client: recordingClient(trace, ok), ask: async () => null, reviewerId: "r", mark: changed });
  assert.deepEqual(trace.requests, [{ method: "POST", path: `/particles/${FIRST}/subjects/undo`, body: { event_id: "ev-2" } }]);
  assert.deepEqual(back, { resolved: true, mark: ASSIGNED });
  // Undoing the assign itself leaves no mark: the belief is subjectless again.
  const gone = await perform("undo-subject", memberCard(SOURCE, brief), { client: recordingClient(trace, ok), ask: async () => null, reviewerId: "r", mark: ASSIGNED });
  assert.deepEqual(gone, { resolved: true, mark: null });
});

test("a 409 keeps the mark and says the subjects moved", async () => {
  const brief = SOURCE.particles![0];
  const trace: Trace = { forms: [], requests: [] };
  const moved: Respond = () => ({ status: 409, body: { detail: "The belief's subjects changed since that write" } });
  const result = await perform("undo-subject", memberCard(SOURCE, brief), { client: recordingClient(trace, moved), ask: async () => null, reviewerId: "r", mark: ASSIGNED });
  assert.deepEqual(result, { resolved: false, notice: SUBJECTS_MOVED_NOTICE });
});

test("a 400 on Undo is a notice to reload, not a failure", async () => {
  const brief = SOURCE.particles![0];
  const trace: Trace = { forms: [], requests: [] };
  const refused: Respond = () => ({ status: 400, body: { detail: "Event 'ev-assign' has already been undone." } });
  const result = await perform("undo-subject", memberCard(SOURCE, brief), { client: recordingClient(trace, refused), ask: async () => null, reviewerId: "r", mark: ASSIGNED });
  assert.equal(result.resolved, false);
  assert.match(result.notice ?? "", /already been undone\. Reload the card/);
});

test("picking the subject already linked sends nothing", async () => {
  const brief = SOURCE.particles![0];
  const trace: Trace = { forms: [], requests: [] };
  const result = await perform("change-subject", memberCard(SOURCE, brief), {
    client: recordingClient(trace, () => undefined),
    ask: async () => ({ subject: PICKED }),
    reviewerId: "r",
    mark: ASSIGNED,
  });
  assert.deepEqual(result, { resolved: false });
  assert.deepEqual(trace.requests.filter((r) => r.method === "POST"), []);
});

test("a typed 36-character name is a name, not an id", async () => {
  const brief = SOURCE.particles![0];
  const typed = "abcdef0123456789abcdef0123456789abcd";
  const trace: Trace = { forms: [], requests: [] };
  await perform("assign-subject", memberCard(SOURCE, brief), {
    client: recordingClient(trace, () => undefined),
    ask: async () => ({ subject: typed }),
    reviewerId: "r",
  });
  assert.deepEqual(trace.requests.filter((r) => r.method === "POST").map((r) => r.body), [{ subject_name: typed }]);
});

test("with no ids on the mark, Change subject and Undo send nothing", async () => {
  const brief = SOURCE.particles![0];
  for (const gesture of ["change-subject", "undo-subject"]) {
    const trace: Trace = { forms: [], requests: [] };
    const result = await perform(gesture, memberCard(SOURCE, brief), { client: recordingClient(trace, () => undefined), ask: async () => null, reviewerId: "r", mark: OLD });
    assert.deepEqual([result, trace.requests], [{ resolved: false }, []]);
  }
});

test("after an action: a mark stays, Undo to nothing drops it, anything else leaves", () => {
  const assign: ActionResult = { resolved: true, assigned: "Particles", mark: ASSIGNED };
  const a = afterMemberAction(SOURCE, FIRST, assign, {});
  assert.deepEqual(a.assigned, { [FIRST]: ASSIGNED });
  assert.equal(a.card.particle_ids?.length, SOURCE.particle_ids?.length);
  // Undo of the assign: the mark goes and the belief stays on the card.
  const undone = afterMemberAction(a.card, FIRST, { resolved: true, mark: null }, a.assigned);
  assert.deepEqual(undone.assigned, {});
  assert.ok(undone.card.particle_ids?.includes(FIRST));
  // Edit on an assigned belief retires it: it leaves, and so does its mark.
  const b = afterMemberAction(a.card, FIRST, { resolved: true }, a.assigned);
  assert.deepEqual(b.assigned, {});
  assert.ok(!b.card.particle_ids?.includes(FIRST));
  assert.equal(b.empty, false);
  const kept = afterMemberAction(SOURCE, FIRST, { resolved: false }, { x: OLD });
  assert.deepEqual([kept.card, kept.assigned, kept.empty], [SOURCE, { x: OLD }, false]);
  const lone: CurationCard = { ...SOURCE, particle_ids: [FIRST], particles: SOURCE.particles?.slice(0, 1) };
  assert.equal(afterMemberAction(lone, FIRST, { resolved: true }, {}).empty, true);
});
