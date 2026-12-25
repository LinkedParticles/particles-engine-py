/*
 * A scripted operator and engine for the core's fixtures: the same fixed
 * answers and engine replies the web UI's golden capture used
 * (clients/web-ui/test/golden/capture.mjs), so the two can be compared.
 */
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import {
  type Answer,
  type AssignedMark,
  type CurationCard,
  CurationClient,
  type Form,
  type SubjectSuggestionItem,
  type WireRequest,
  type WireResponse,
  perform,
} from "../src/index.ts";

export const FIXTURES = join(dirname(fileURLToPath(import.meta.url)), "..", "fixtures");

export function loadCards(): (CurationCard & { fixture: string })[] {
  return JSON.parse(readFileSync(join(FIXTURES, "cards.json"), "utf8")).cards;
}

const ANSWERS: Record<string, string> = {
  subject: "Example subject",
  subjects: "Alpha, Beta",
  content: "Scripted revised claim",
  entry_id: "entry-1",
  text: "Scripted source text",
  note: "scripted note",
};

/** The fixed operator: confirm with the first choice and the scripted values. */
export function scriptedAnswer(form: Form): Record<string, string> {
  const out: Record<string, string> = {};
  for (const f of form.fields ?? []) {
    if (f.type === "choice") out[f.name] = f.options?.[0]?.value ?? "";
    // A checkbox list keeps what it checked at first, else checks the first option.
    else if (f.type === "choices") out[f.name] = f.value ?? f.options?.[0]?.value ?? "";
    else out[f.name] = ANSWERS[f.name] ?? f.value ?? `scripted ${f.name}`;
  }
  return out;
}

export type Respond = (req: WireRequest) => WireResponse | undefined;

/** Engine replies that let each multi-step flow run to its end. */
export function engineFor(card: CurationCard): Respond {
  return (req) => {
    const body = req.body as { dry_run?: boolean } | undefined;
    if (/^\/corpus\/[^/]+\/retract$/.test(req.path) && body?.dry_run) {
      return { status: 200, body: { retracted_ids: ["r-1", "r-2"] } };
    }
    if (/^\/particles\/[^/]+\/subjects\/accept$/.test(req.path)) {
      return { status: 200, body: { particle_id: "p", event_id: "event-accept-1", subject_ids: ["22222222-2222-4222-8222-222222222222"], subjects: [] } };
    }
    if (req.method === "GET" && req.path.startsWith("/curation/cards/")) {
      return { status: 200, body: fullCard(card) };
    }
    if (req.method === "GET" && /^\/particles\/[^/]+\/subject-suggestions/.test(req.path)) {
      return { status: 200, body: NEARBY };
    }
    return undefined;
  };
}

/**
 * The whole card as `GET /curation/cards/{key}` answers it: every belief
 * briefed in the card's order, a suggested one with its suggestion, and
 * `dismiss` offered while a belief with no suggestion is left.
 */
export function fullCard(card: CurationCard): CurationCard {
  const full = structuredClone(card);
  const briefed = new Map((card.particles ?? []).map((b) => [b.particle_id, b]));
  const suggested = card.suggested_subjects ?? {};
  full.particles = (card.particle_ids ?? []).map((id, i) => ({
    particle_id: id,
    content: `Full brief ${i}`,
    effective_confidence: 0.5,
    status: "ACTIVE",
    subject_labels: [],
    ...((suggested[id] ?? []).length ? { suggested_subjects: briefed.get(id)?.suggested_subjects ?? suggested[id] } : {}),
  }));
  const ids = card.particle_ids ?? [];
  const some = ids.some((id) => (suggested[id] ?? []).length > 0);
  if (card.kind === "subjectless_source" && some) {
    full.suggested_gestures = ids.some((id) => !(suggested[id] ?? []).length) ? ["dismiss", "snooze"] : ["snooze"];
  }
  return full;
}

/**
 * What the suggestions route answers for any belief in these fixtures:
 * one subject the claim names and one its neighbours carry. The
 * first is the subject fixture 10's first belief already has a suggestion
 * for, so that row does not repeat it.
 */
export const NEARBY: SubjectSuggestionItem[] = [
  {
    subject: { id: "22222222-2222-4222-8222-222222222222", canonical_name: "operator-guide.md" } as SubjectSuggestionItem["subject"],
    named: true,
    neighbours: 0,
  },
  {
    subject: { id: "44444444-4444-4444-8444-444444444444", canonical_name: "curation queue" } as SubjectSuggestionItem["subject"],
    named: true,
    neighbours: 2,
  },
  {
    subject: { id: "55555555-5555-4555-8555-555555555555", canonical_name: "particles-engine-py" } as SubjectSuggestionItem["subject"],
    named: false,
    neighbours: 7,
  },
];

/** `NEARBY` for each of a card's beliefs: what a client holds once it has read them. */
export function nearbyFor(card: CurationCard): Record<string, SubjectSuggestionItem[]> {
  return Object.fromEntries((card.particle_ids ?? []).map((id) => [id, NEARBY]));
}

export interface Trace {
  forms: Form[];
  requests: WireRequest[];
  resolved?: boolean;
  notice?: string;
  error?: unknown;
  dismissed?: string[];
}

/** A client whose wire is a recording of every request. */
export function recordingClient(trace: Trace, respond: Respond): CurationClient {
  return new CurationClient({
    transport: async (req) => {
      trace.requests.push(req.body === undefined ? { method: req.method, path: req.path } : req);
      return respond(req) ?? { status: 200, body: {} };
    },
    facts: () => ({ hasToken: true, baseUrl: "http://engine.test" }),
    depositedBy: "web-ui",
  });
}

/** Run one gesture with the scripted operator; "cancel" refuses the first form. */
export async function run(
  gesture: string,
  card: CurationCard,
  respond: Respond,
  mode: "answer" | "cancel" = "answer",
  mark?: AssignedMark,
  pick?: { subjectId: string; name: string },
): Promise<Trace> {
  const trace: Trace = { forms: [], requests: [] };
  const ask = async (form: Form): Promise<Answer> => {
    trace.forms.push(structuredClone(form));
    return mode === "cancel" ? null : scriptedAnswer(form);
  };
  try {
    const result = await perform(gesture, card, {
      client: recordingClient(trace, respond),
      ask,
      reviewerId: "reviewer-1",
      ...(mark ? { mark } : {}),
      ...(pick ? { pick } : {}),
    });
    trace.resolved = result.resolved;
    if (result.notice) trace.notice = result.notice;
    if (result.dismissed) trace.dismissed = result.dismissed;
  } catch (e) {
    trace.error = e;
  }
  return trace;
}
