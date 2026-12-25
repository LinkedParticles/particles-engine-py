/*
 * #/browse?particle_id=… — one particle's own page.
 *
 * A particle id is an address: `GET /particles/{id}` answers it, and this
 * page is that call drawn (PARITY rule 6). It is where an id shown anywhere
 * else in the app leads: a Curate card's boxes and its retirement record link
 * here, and so does an id typed into Browse. A graph scope cannot stand in
 * for it, because a retired claim is in no current render and a claim with no
 * subject is in no subject's neighbourhood.
 *
 * The page shows the claim as the store holds it, then what the engine says
 * about it on three more reads, each drawn when it answers and none holding
 * the page up: its subjects' names (`GET /subjects/{id}`), the source passage
 * (`GET /particles/{id}/source`) and the operator events that touched it
 * (`GET /events?particle=`). The confidence shown is the stored value; this
 * page asks for no ranking, so it shows no effective confidence and computes
 * none (PARITY rule 3).
 */
import { conflictCardKey } from "../../curation-core/src/index.ts";
import { ApiError, OperatorEvent, Particle, ParticlesApiClient, SourcePassage } from "./api";
import { routeHash } from "./router";
import { reasonNote, statusText } from "./status";

export interface ParticleViewDeps {
  client: ParticlesApiClient;
  onNeedsSettings: () => void;
}

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

/**
 * The particle id a typed value names, or null when it is not one. A full id
 * only, with the `p-` / `p:` prefix the CLI prints allowed: the route answers
 * no shorter form.
 */
export function particleIdOf(text: string): string | null {
  const bare = text.trim().replace(/^p[-:]/i, "");
  // As typed: the route matches an id exactly.
  return UUID.test(bare) ? bare : null;
}

/** How many events the page asks for; a longer history says it was cut. */
export const EVENTS_SHOWN = 20;

/** The hash of a particle's page. */
export function particleHash(particleId: string): string {
  return routeHash("browse", { particle_id: particleId });
}

/** How each `match` of a source passage reads. */
const MATCH_NOTES: Record<string, string> = {
  EXACT: "the passage the extractor read",
  LOCATED: "the paragraph that best matches the claim, found by word overlap: a reading aid, not a verification",
  WHOLE: "the whole snapshot",
};

export function renderParticleView(
  container: HTMLElement,
  deps: ParticleViewDeps,
  particleId: string,
  /** What to offer under a failed lookup: Browse's scope picker. */
  fallback: () => HTMLElement,
): void {
  container.innerHTML = "";
  const view = el("div", "particle-view");
  container.appendChild(view);
  view.appendChild(el("div", "empty", "Loading the particle…"));
  void load(view, deps, particleId, fallback);
}

async function load(
  view: HTMLElement,
  deps: ParticleViewDeps,
  particleId: string,
  fallback: () => HTMLElement,
): Promise<void> {
  let p: Particle;
  try {
    p = await deps.client.particle(particleId);
  } catch (e) {
    if (e instanceof ApiError && e.kind === "not-configured") {
      deps.onNeedsSettings();
      return;
    }
    const missing = e instanceof ApiError && e.kind === "not-found";
    const text = missing
      ? `No particle has the id ${particleId}.` +
        (particleIdOf(particleId) ? "" : " A particle is addressed by its full id.")
      : e instanceof ApiError
        ? e.message
        : String(e);
    view.replaceChildren(banner("error", text), fallback());
    return;
  }
  const id = p.id ?? particleId;
  const page = el("div", "settings particle-page");
  view.replaceChildren(page);

  page.appendChild(el("h2", "", `Particle ${id.slice(0, 8)}`));
  const full = el("div", "pv-id");
  full.appendChild(el("code", "", id));
  page.appendChild(full);

  const head = el("div", "pv-status");
  head.appendChild(el("span", `chip ${p.status}`, statusText(p.status ?? "", p.status_reason)));
  const note = reasonNote(p.status_reason);
  if (note) head.appendChild(el("span", "pv-note", `${note[0].toUpperCase()}${note.slice(1)}.`));
  page.appendChild(head);

  page.appendChild(el("div", "pv-claim", (p.status === "RETRACTED" ? "☒ " : "") + (p.content ?? "")));
  page.appendChild(el("div", "kv", factsOf(p).join(" · ")));
  // An open conflict's own record says so at once; whether a claim is
  // contested is the engine's to compose, so its row waits for that answer.
  const conflict = el("div", "pv-conflict");
  if (p.status === "INCONSISTENCY") conflict.appendChild(conflictRow("This record is an open conflict", id));
  else void fillContested(conflict, deps.client, id);
  page.appendChild(conflict);
  if (p.supersedes) {
    const row = el("div", "kv", "Revises ");
    row.appendChild(particleLink(p.supersedes));
    page.appendChild(row);
  }
  if ((p.tags ?? []).length) page.appendChild(el("div", "kv", `tags: ${(p.tags ?? []).join(", ")}`));

  const subjects = section(page, "Subjects");
  const source = section(page, "Source");
  const events = section(page, "Events");
  void fillSubjects(subjects, deps.client, p.subject_ids ?? []);
  void fillSource(source, deps.client, id);
  void fillEvents(events, deps.client, id);
}

/** The stored facts of the claim, as one line. */
function factsOf(p: Particle): string[] {
  const out: string[] = [];
  const stored = p.confidence?.value;
  if (typeof stored === "number") out.push(`stored confidence ${stored.toFixed(2)}`);
  if (p.asserted_at) out.push(`asserted ${day(p.asserted_at)}`);
  if (p.valid_from) out.push(`valid from ${day(p.valid_from)}`);
  if (p.valid_until) out.push(`valid until ${day(p.valid_until)}`);
  if (p.particle_type) out.push(String(p.particle_type));
  if (p.assertion_modality) out.push(String(p.assertion_modality));
  if (p.asserted_by) out.push(`asserted by ${p.asserted_by}`);
  return out;
}

/** A line naming an open conflict, with its evidence and its card one step away. */
function conflictRow(lead: string, record: string, caveat?: string | null): HTMLElement {
  const row = el("div", "kv contested-kv", `${lead} · `);
  const evidence = el("a", "", "show the conflict");
  evidence.setAttribute("href", routeHash("browse", { scope: "inconsistency", inconsistency_id: record }));
  const card = el("a", "", "resolve it in Curate →");
  card.setAttribute("href", routeHash("curate", { card: conflictCardKey(record) }));
  row.append(evidence, document.createTextNode(" · "), card);
  if (caveat) row.appendChild(document.createTextNode(` · ${caveat}`));
  return row;
}

/**
 * The claim's contested badge, as the engine composes it: the
 * bases that fired, never blended, and the open conflict when one is among
 * them. A claim no basis fired on draws nothing, and so does a failed read:
 * the badge is an addition to the page, never a condition of it.
 */
async function fillContested(box: HTMLElement, client: ParticlesApiClient, id: string): Promise<void> {
  let badge;
  try {
    badge = (await client.contestedBadges([id]))[id];
  } catch {
    return;
  }
  if (!badge) return;
  const lead = `contested, bases: ${(badge.bases ?? []).join(", ")}`;
  if (badge.inconsistency_id) {
    box.appendChild(conflictRow(lead, badge.inconsistency_id, badge.caveat));
  } else {
    box.appendChild(el("div", "kv contested-kv", badge.caveat ? `${lead} · ${badge.caveat}` : lead));
  }
}

async function fillSubjects(box: HTMLElement, client: ParticlesApiClient, ids: string[]): Promise<void> {
  if (ids.length === 0) {
    box.appendChild(el("div", "kv", "Attached to no subject."));
    return;
  }
  // A subject that is gone must not hide the rest: each keeps its id as its name.
  const named = await Promise.allSettled(ids.map((sid) => client.subject(sid)));
  for (const [i, sid] of ids.entries()) {
    const got = named[i];
    const name = got.status === "fulfilled" ? got.value.canonical_name : undefined;
    const a = el("a", "", name || sid);
    a.setAttribute("href", routeHash("browse", { scope: "subject", subject_id: sid }));
    const row = el("div", "pv-row");
    row.appendChild(a);
    box.appendChild(row);
  }
}

async function fillSource(box: HTMLElement, client: ParticlesApiClient, id: string): Promise<void> {
  let s: SourcePassage;
  try {
    s = await client.particleSource(id);
  } catch (e) {
    box.appendChild(el("div", "kv", `The source could not be read: ${messageOf(e)}`));
    return;
  }
  if (s.uri_r) {
    const row = el("div", "pv-row");
    if (s.source_type) row.appendChild(document.createTextNode(`${s.source_type} · `));
    row.appendChild(sourceLink(s.uri_r));
    box.appendChild(row);
  }
  if (s.match === "UNAVAILABLE" || !s.text) {
    box.appendChild(el("div", "kv", s.note || "The source passage is not available."));
    return;
  }
  const details = document.createElement("details");
  details.className = "pv-passage";
  const how = MATCH_NOTES[s.match] ?? String(s.match).toLowerCase();
  details.appendChild(el("summary", "", `Source passage: ${how}`));
  details.appendChild(el("pre", "", s.text));
  if (s.truncated) details.appendChild(el("div", "kv", "The passage is cut short here."));
  if (s.note) details.appendChild(el("div", "kv", s.note));
  box.appendChild(details);
}

async function fillEvents(box: HTMLElement, client: ParticlesApiClient, id: string): Promise<void> {
  let events: OperatorEvent[];
  try {
    events = await client.particleEvents(id, EVENTS_SHOWN);
  } catch (e) {
    box.appendChild(el("div", "kv", `The event log could not be read: ${messageOf(e)}`));
    return;
  }
  if (events.length === 0) {
    box.appendChild(el("div", "kv", "No operator event names this particle."));
    return;
  }
  for (const ev of events) {
    const row = el("div", "pv-event");
    row.appendChild(el("div", "pv-row", `${stamp(ev.occurred_at)} · ${ev.event_type} · by ${ev.actor}`));
    if (ev.reason) row.appendChild(el("div", "kv", ev.reason));
    // The other claims the event touched: for a retirement, the replacement.
    const others = (ev.refs ?? []).filter((r) => r.ref_kind === "particle" && r.ref_id !== id);
    if (others.length) {
      const line = el("div", "kv", "with ");
      others.forEach((r, i) => {
        if (i) line.appendChild(document.createTextNode(", "));
        line.appendChild(particleLink(r.ref_id));
      });
      row.appendChild(line);
    }
    row.appendChild(el("div", "kv pv-event-id", `event ${ev.event_id}`));
    box.appendChild(row);
  }
  // A full answer may have been cut: say so, so the list is not read as whole.
  if (events.length >= EVENTS_SHOWN) {
    box.appendChild(
      el("div", "kv pv-event", `These are the ${EVENTS_SHOWN} newest events. Older ones are not listed here.`),
    );
  }
}

// ---------------------------------------------------------------------------
// Small DOM helpers
// ---------------------------------------------------------------------------

function section(page: HTMLElement, title: string): HTMLElement {
  const box = el("div", "pv-section");
  box.appendChild(el("h3", "", title));
  page.appendChild(box);
  return box;
}

/** A particle id as a link to its own page, shown by its short form. */
function particleLink(particleId: string): HTMLElement {
  const a = el("a", "", `particle ${particleId.slice(0, 8)} →`);
  a.setAttribute("href", particleHash(particleId));
  a.title = particleId;
  return a;
}

/** A link only for an http(s) address; anything else is text (a `javascript:` href would run on the origin that holds the bearer). */
function sourceLink(uri: string): Node {
  if (!/^https?:\/\//.test(uri)) return document.createTextNode(uri);
  const a = document.createElement("a");
  a.href = uri;
  a.target = "_blank";
  a.rel = "noopener noreferrer";
  a.textContent = uri;
  return a;
}

function day(value: unknown): string {
  return String(value ?? "").slice(0, 10);
}

/** `2026-11-30 12:11 UTC`, from the engine's ISO instant. */
function stamp(value: unknown): string {
  const raw = String(value ?? "");
  // An instant with no zone is UTC, as the store writes it; `Date` would read it as local.
  const at = new Date(/(Z|[+-]\d\d:?\d\d)$/.test(raw) ? raw : `${raw}Z`);
  if (Number.isNaN(at.getTime())) return raw;
  return `${at.toISOString().slice(0, 16).replace("T", " ")} UTC`;
}

function messageOf(e: unknown): string {
  return e instanceof ApiError ? e.message : String(e);
}

function el(tag: string, cls?: string, text?: string): HTMLElement {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function banner(cls: "error" | "info", text: string): HTMLElement {
  const b = el("div", `banner ${cls}`);
  b.textContent = text;
  return b;
}
