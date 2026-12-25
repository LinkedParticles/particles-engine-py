/*
 * The core's executable contract: for every example card, the
 * view the core produces, and for every action the forms it asks, the
 * scripted answers, the exact requests and the result. A client that cannot
 * import this package checks itself against fixtures/contract.json.
 */
import {
  type AssignedMark,
  type CurationCard,
  type WireRequest,
  cardView,
  failureOf,
  foldsOthers,
  memberCard,
  nearbyWanted,
  swipeGesture,
  withoutOthers,
} from "../src/index.ts";
import { engineFor, fullCard, loadCards, nearbyFor, run, scriptedAnswer, type Trace } from "./harness.mts";

function traceData(t: Trace) {
  return {
    forms: t.forms.map((form) => ({ form, answer: scriptedAnswer(form) })),
    requests: t.requests,
    result: t.error === undefined ? { resolved: t.resolved, ...(t.notice ? { notice: t.notice } : {}), ...(t.dismissed ? { dismissed: t.dismissed } : {}) } : failureOf(t.error),
  };
}

/** A belief's mark as an engine with the change-subject routes leaves it after an assign. */
const ASSIGNED_MARK: AssignedMark = {
  subject: "Example subject",
  subjectId: "11111111-1111-4111-8111-111111111111",
  eventId: "event-assign-1",
};

const FAILURES: [number, unknown][] = [
  [401, {}],
  [403, { detail: "Belief writes are disabled for store 'default'." }],
  [404, { detail: "No open card with key 'stale:errors'." }],
  [500, {}],
  [503, { detail: "This engine has no PARTICLES_API_KEY, so it serves reads only." }],
];

export async function buildContract() {
  const cards: Record<string, unknown> = {};
  for (const card of loadCards()) {
    const view = cardView(card, { readOnly: false });
    const actions: Record<string, unknown> = {};
    for (const a of view.actions.filter((x) => x.enabled)) {
      actions[a.gesture] = {
        confirm: traceData(await run(a.gesture, structuredClone(card), engineFor(card))),
        cancel: traceData(await run(a.gesture, structuredClone(card), engineFor(card), "cancel")),
      };
    }
    const entry: Record<string, unknown> = {
      card,
      view,
      readOnlyView: cardView(card, { readOnly: true }),
      actions,
      swipe: { right: swipeGesture(card, "right", false), left: swipeGesture(card, "left", false) },
    };
    if (card.kind === "subjectless_source" && card.particles?.length) {
      const member = memberCard(card, card.particles[0]);
      const members: Record<string, unknown> = {};
      const offered = (card.particles[0].suggested_subjects ?? []).length
        ? ["accept-subject", "assign-subject", "supersede", "retract"]
        : ["assign-subject", "supersede", "retract"];
      for (const g of offered) {
        members[g] = traceData(await run(g, member, engineFor(card)));
      }
      entry.member = { card: member, actions: members };
      if (offered.includes("accept-subject")) {
        // the engine would link something else now, so it writes
        // nothing and answers 409 with the current suggestion.
        const moved = { detail: "The suggested subject for this belief changed since it was read.", suggested_subjects: [] };
        entry.member = {
          ...(entry.member as object),
          refused: {
            answer: { status: 409, body: moved },
            ...traceData(await run("accept-subject", member, () => ({ status: 409, body: moved }))),
          },
        };
      }
      // the belief once assigned here, with Change subject and Undo.
      const assigned: Record<string, unknown> = {};
      for (const g of ["change-subject", "undo-subject"]) {
        assigned[g] = traceData(await run(g, member, engineFor(card), "answer", ASSIGNED_MARK));
      }
      entry.assigned = {
        mark: ASSIGNED_MARK,
        view: cardView(card, { readOnly: false, assigned: { [card.particles[0].particle_id]: ASSIGNED_MARK } }),
        actions: assigned,
      };
    }
    // every row that takes a subject fetches up to three nearby
    // ones (`fetch`), and a press on one assigns that subject id with no form.
    const wanted = nearbyWanted(view);
    if (wanted.length) {
      const answers = nearbyFor(card);
      const drawn = cardView(card, { readOnly: false, nearby: answers });
      const row = drawn.refs.find((r) => r.type === "brief" && (r.subjects ?? []).length > 0);
      const pick = row && row.type === "brief" ? (row.subjects ?? [])[0] : undefined;
      const lone = card.kind !== "subjectless_source";
      const brief = (card.particles ?? []).find((b) => b.particle_id === (row && row.type === "brief" ? row.brief.particleId : ""));
      entry.nearby = {
        fetch: wanted.map((id) => ({ method: "GET", path: `/particles/${id}/subject-suggestions?limit=3` })),
        answers,
        view: drawn,
        ...(pick && brief
          ? {
              pick,
              press: traceData(
                await run("assign-subject", lone ? structuredClone(card) : memberCard(card, brief), engineFor(card), "answer", undefined, {
                  subjectId: pick.subjectId,
                  name: pick.name,
                }),
              ),
            }
          : {}),
      };
    }
    // The fold line opens the whole card, and there `dismiss` names only the
    // beliefs with no suggestion (§2).
    if (foldsOthers(card)) {
      const full = fullCard(card);
      const opened = { readOnly: false, others: true };
      const dismissed = await run("dismiss", structuredClone(full), engineFor(full));
      entry.others = {
        open: { method: "GET", path: `/curation/cards/${encodeURIComponent(card.key ?? "")}` },
        card: full,
        view: cardView(full, opened),
        dismiss: traceData(dismissed),
        after: cardView(withoutOthers(full, dismissed.dismissed ?? []), opened),
      };
    }
    cards[card.fixture] = entry;
  }
  const plain = loadCards().find((c) => c.key === "stale:errors") as CurationCard;
  const failures: Record<string, unknown> = {};
  for (const [status, body] of FAILURES) {
    const t = await run("affirm", structuredClone(plain), (_req: WireRequest) => ({ status, body }));
    failures[String(status)] = { answer: { status, body }, ...traceData(t) };
  }
  return {
    comment:
      "The curation core's contract, generated by `npm run fixtures`. " +
      "Every client renders `view` and must send `requests` for the scripted `answer`s.",
    cards,
    failures,
  };
}
