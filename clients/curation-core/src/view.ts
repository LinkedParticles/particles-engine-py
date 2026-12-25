/*
 * What a curation card shows, and in what order, as plain data.
 *
 * A renderer draws a `CardView` with its own controls and styling; nothing
 * here knows how. Every string a card shows is written here, so all clients
 * word a card the same way.
 */
import type {
  ConflictBrief,
  CurationCard,
  DuplicateVerdict,
  ObserverScopeBrief,
  ParticleBrief,
  SubjectSuggestionItem,
  SuggestedSubject,
} from "./schema.ts";
import {
  gestureAvailability,
  gestureHint,
  gestureLabel,
  isDangerGesture,
  primaryGesture,
  retiredRuling,
  retiredValueHint,
} from "./gestures.ts";
import { reasonNote, statusText } from "./status.ts";

/** One control a card offers: an engine gesture, worded for this card's kind. */
export interface ActionView {
  gesture: string;
  label: string;
  /** What it does, one line; empty when there is nothing to add. */
  hint: string;
  /** The card's dominant safe gesture (the web UI's swipe right). */
  primary: boolean;
  /** Destructive: a renderer marks it as such. */
  danger: boolean;
  /** False for a gesture this client cannot send; `note` says why. */
  enabled: boolean;
  note?: string;
}

/** A link a renderer may make clickable: only http(s) addresses are. */
export interface LinkText {
  text: string;
  linkable: boolean;
}

/**
 * A stretch of a line. One that names a belief carries its id, so a renderer
 * can link it to that belief's own page.
 */
export interface TextPart {
  text: string;
  particleId?: string;
}

/** One belief, as the card's brief describes it. */
export interface BriefView {
  particleId: string;
  /** The link to the belief's own page: "particle 1a2b3c4d →". */
  linkLabel: string;
  claim: string;
  /** Subjects, confidence, status, assertion date, scope: joined by " · ". */
  meta?: string;
  /** The plain reading of the status reason, as a sentence. */
  reason?: string;
  source?: LinkText;
  /** One line per subject the store would link a subjectless belief to. */
  suggested?: string[];
}

/**
 * One of the store's nearest subjects for a belief, as a button under its
 * claim. Pressing it assigns that subject, the write the Assign
 * form makes.
 */
export interface NearbySubject {
  subjectId: string;
  /** The subject's name, for the mark the assign leaves. */
  name: string;
  /** "Named in the claim: `curation queue`" or "On 7 similar claims: `particles-engine-py`". */
  label: string;
}

/** The evidence a card shows under its diagnostic, in order. */
export type RefBlock =
  | { type: "side"; label: string; flagged: boolean }
  | {
      type: "brief";
      brief: BriefView;
      flagged: boolean;
      actions?: ActionView[];
      /** "Subject assigned: …" or "Subject changed: …", for a belief of a source card assigned here. */
      assigned?: string;
      /**
       * True on a subjectless belief that takes subject buttons: a client
       * reads the store's nearest subjects for it when it draws the row
       * (`nearbyWanted`, `fetchNearby`) and passes them back as `nearby`.
       */
      row?: boolean;
      /** The store's nearest subjects for the belief, once the client has read them. */
      subjects?: NearbySubject[];
    }
  /**
   * The line a source card folds its beliefs with no suggestion under.
   * Pressing it opens the list (the client loads the whole
   * card first when it holds only the suggested beliefs), or closes it.
   */
  | { type: "others"; label: string; open: boolean }
  | { type: "gone"; text: string }
  | { type: "ids"; text: string }
  | { type: "show-all"; label: string }
  /**
   * Where a paged source card stands: `start` is the index of the first belief
   * drawn (after clamping), and `previous` / `next` say which way can move.
   */
  | { type: "pager"; text: string; start: number; size: number; previous: boolean; next: boolean }
  | { type: "verdict"; text: string }
  | { type: "note"; text: string }
  /** Lines a renderer keeps folded under `summary` until the operator opens them. */
  | { type: "details"; summary: string; lines: TextPart[][] }
  | { type: "break" }
  | { type: "url"; url: LinkText };

export interface HelpRow {
  label: string;
  hint: string;
}

export interface CardView {
  key: string;
  kind: string;
  title: string;
  /** "leverage 0.42", when the card carries one. */
  leverage?: string;
  question?: string;
  diagnostic: string;
  /** The open conflict behind the card, for a link to its evidence. */
  evidence?: { label: string; inconsistencyId: string };
  refs: RefBlock[];
  actions: ActionView[];
  /** "What do these do?": one row per offered action with a hint. */
  help: HelpRow[];
}

/**
 * What this client did to one belief's subject in the current card visit:
 * the subject now linked, the engine event that linked it,
 * and the mark it replaced, so Undo can step back one write at a time.
 * Plain data, like every other view input.
 */
export interface AssignedMark {
  /** The subject's name as the client showed it. */
  subject: string;
  /**
   * The linked subject's id; absent from an engine without the change-subject
   * routes, and after accepting a suggestion that linked several subjects.
   */
  subjectId?: string;
  /** The event Undo names; absent from an engine without the change-subject routes. */
  eventId?: string;
  /** True once the operator changed the subject they first assigned. */
  changed?: boolean;
  /** The mark this write replaced; absent for the first assign. */
  previous?: AssignedMark;
}

export interface ViewOptions {
  /** A 403 turned the client read-only: no write action is offered. */
  readOnly: boolean;
  /**
   * The beliefs of this card the operator assigned a subject to in this
   * client, by particle id, with what was assigned. Each stays on the card,
   * marked, until the card is left, so a mistake can still be corrected.
   */
  assigned?: Readonly<Record<string, AssignedMark>>;
  /**
   * Draw a source card's beliefs a page at a time, `size` from `start`. A
   * surface whose drawing has a size bound sets it: the Claude Code pane
   * refuses a tree past 100,000 characters, which a few hundred beliefs pass.
   * Left out, every briefed belief is drawn.
   */
  page?: { start: number; size: number };
  /**
   * The operator opened the list of a source card's beliefs with no
   * suggestion. The card then draws them under the fold line
   * and offers `dismiss`, which names only them.
   */
  others?: boolean;
  /**
   * The store's nearest subjects for the beliefs the client has read them
   * for, by particle id. An empty list is a read that found
   * none or failed: the row is drawn without buttons and is not asked again.
   */
  nearby?: Readonly<Record<string, readonly SubjectSuggestionItem[]>>;
}

/** How many of the store's nearest subjects a row offers as buttons. */
export const NEARBY_LIMIT = 3;

/** Why a nearby subject is offered: "Named in the claim", "On 7 similar claims", or both. */
export function nearbyReason(named: boolean, neighbours: number): string {
  const similar = `${neighbours} similar claim${neighbours === 1 ? "" : "s"}`;
  if (named) return neighbours > 0 ? `Named in the claim, on ${similar}` : "Named in the claim";
  return `On ${similar}`;
}

/**
 * The buttons a row shows for what the suggestions route answered: at most
 * `NEARBY_LIMIT`, never a subject the row's own suggestion already names.
 */
export function nearbySubjects(
  found: readonly SubjectSuggestionItem[],
  suggested: readonly SuggestedSubject[] = [],
): NearbySubject[] {
  const shown = new Set(suggested.map((s) => s.subject_id).filter(Boolean));
  const out: NearbySubject[] = [];
  for (const item of found) {
    const id = item.subject.id;
    if (typeof id !== "string" || id === "" || shown.has(id)) continue;
    const name = item.subject.canonical_name;
    out.push({ subjectId: id, name, label: `${nearbyReason(item.named, item.neighbours)}: \`${name}\`` });
    if (out.length === NEARBY_LIMIT) break;
  }
  return out;
}

/** The beliefs of a subjectless card that carry a suggested subject, in the card's order. */
export function suggestedIds(card: CurationCard): string[] {
  const byCard = card.suggested_subjects ?? {};
  const byBrief = new Set(
    (card.particles ?? []).filter((b) => (b.suggested_subjects ?? []).length > 0).map((b) => b.particle_id),
  );
  return (card.particle_ids ?? []).filter((id) => (byCard[id] ?? []).length > 0 || byBrief.has(id));
}

/** The beliefs of a source card with no suggested subject, in the card's order. */
export function otherIds(card: CurationCard): string[] {
  const suggested = new Set(suggestedIds(card));
  return (card.particle_ids ?? []).filter((id) => !suggested.has(id));
}

/** True for a source card drawn by its suggested beliefs, the others folded. */
export function foldsOthers(card: CurationCard): boolean {
  return card.kind === "subjectless_source" && suggestedIds(card).length > 0;
}

/** True when the card holds briefs for fewer beliefs than it names, so opening its others loads it whole. */
export function needsFullCard(card: CurationCard): boolean {
  return (card.particles ?? []).length < (card.particle_ids ?? []).length;
}

/** The fold line: "55 others with no subject". */
export function othersText(count: number): string {
  return `${count.toLocaleString()} ${count === 1 ? "other" : "others"} with no subject`;
}

/** What `dismiss` does on a card whose others are open: it names only them. */
export const OTHERS_DISMISS_HINT =
  "The beliefs with no suggested subject can stand without one. Hides those for good; the ones with a suggestion stay on the card.";

/**
 * The beliefs a drawn card wants the store's nearest subjects for and the
 * client has not read yet. A client reads each with
 * `fetchNearby`, keeps the answers, and draws the card again with `nearby`.
 */
export function nearbyWanted(view: CardView, nearby: Readonly<Record<string, unknown>> = {}): string[] {
  return view.refs.flatMap((r) => (r.type === "brief" && r.row && !(r.brief.particleId in nearby) ? [r.brief.particleId] : []));
}

/** The gestures each belief on a source card offers. */
export const MEMBER_GESTURES = ["assign-subject", "supersede", "retract"];
/**
 * What a belief offers once a subject is assigned to it here: Change subject
 * and Undo, which edit that one link in place. An engine without
 * the change-subject routes answers no event, so its rows keep Edit, the
 * correction they had.
 */
export const ASSIGNED_GESTURES = ["change-subject", "undo-subject"];
export const ASSIGNED_GESTURES_OLD_ENGINE = ["supersede"];

/** What a belief offers after a suggestion linked it to several subjects: there is no one link to change. */
export const ASSIGNED_GESTURES_SEVERAL = ["undo-subject"];
/** What a belief with a suggested subject offers: the suggestion first. */
export const SUGGESTED_MEMBER_GESTURES = ["accept-subject", ...MEMBER_GESTURES];

/** The gestures one assigned belief offers, by what its mark carries. */
export function assignedGestures(mark: AssignedMark): string[] {
  if (mark.subjectId && mark.eventId) return ASSIGNED_GESTURES;
  return mark.eventId ? ASSIGNED_GESTURES_SEVERAL : ASSIGNED_GESTURES_OLD_ENGINE;
}

/**
 * The brief's line for one suggested subject: the name the belief spells, the
 * kind of thing it names in a plain word, the project that scopes it, and
 * "new" when accepting would create the subject.
 */
export function suggestedText(s: SuggestedSubject): string {
  const label = s.class_label || s.token_class;
  return `Suggested subject: \`${s.name}\` (${label}, in ${s.project}${s.subject_id ? "" : "; new"})`;
}
/** The action a source card offers once every belief on it is assigned. */
export const NEXT_CARD = "next-card";
export const NEXT_CARD_LABEL = "Next card";

export function assignedText(subject: string): string {
  return `Subject assigned: ${subject}`;
}

export function changedText(subject: string): string {
  return `Subject changed: ${subject}`;
}

/** The line a mark draws on its belief. */
export function markText(mark: AssignedMark): string {
  return mark.changed ? changedText(mark.subject) : assignedText(mark.subject);
}

/** The fold a demotion card keeps its retirement record under. */
export const RETIREMENT_DETAILS_SUMMARY = "How was it retired?";

/** The link from a belief to its own page, by the short id `particles particle show` accepts. */
export function particleLinkLabel(particleId: string): string {
  return `particle ${particleId.slice(0, 8)} →`;
}

/** `text` cut at each of `ids` it names, so a renderer can link them. */
export function textParts(text: string, ids: readonly string[]): TextPart[] {
  const known = ids.filter(Boolean);
  const out: TextPart[] = [];
  let rest = text;
  while (rest) {
    let at = -1;
    let hit = "";
    for (const id of known) {
      const i = rest.indexOf(id);
      if (i !== -1 && (at === -1 || i < at)) [at, hit] = [i, id];
    }
    if (at === -1) break;
    if (at > 0) out.push({ text: rest.slice(0, at) });
    out.push({ text: hit, particleId: hit });
    rest = rest.slice(at + hit.length);
  }
  if (rest) out.push({ text: rest });
  return out;
}

export const PAGE_PREVIOUS_LABEL = "Previous";
export const PAGE_NEXT_LABEL = "Next";

/** Which beliefs of a paged source card are drawn, counted from one. */
export function pageText(first: number, last: number, total: number): string {
  return `Beliefs ${first}–${last} of ${total}`;
}

export function cardView(card: CurationCard, opts: ViewOptions): CardView {
  const kind = card.kind ?? "";
  const view: CardView = {
    key: card.key ?? "",
    kind,
    title: card.title ?? kind.replace(/_/g, " "),
    diagnostic: diagnosticOf(card),
    refs: refsOf(card, opts),
    actions: allAssigned(card, opts) ? [nextCardAction()] : actionsOf(card, opts),
    help: helpOf(card, opts),
  };
  if (typeof card.leverage === "number") view.leverage = `leverage ${card.leverage.toFixed(2)}`;
  if (card.question) view.question = card.question;
  if (card.inconsistency_id) {
    view.evidence = {
      label: "show the conflicting beliefs (graph) →",
      inconsistencyId: card.inconsistency_id,
    };
  }
  return view;
}

/**
 * The card's diagnostic line. A conflict card draws both of its claims, so it
 * shows only what its diagnostic adds to their quotes: the engine's
 * `conflict_note`, often nothing. An engine too old to send the note sends
 * the diagnostic alone. A demotion card's diagnostic quotes its two claims
 * and the retirement's reason, all of which its two boxes show, so it draws
 * none.
 */
function diagnosticOf(card: CurationCard): string {
  if (drawsConflict(card) && typeof card.conflict_note === "string") return card.conflict_note;
  if (drawsDemotion(card)) return "";
  return card.diagnostic ?? "";
}

/** True when a demotion card draws its retired claim and the replacement, one box each. */
function drawsDemotion(card: CurationCard): boolean {
  return card.kind === "demotion" && !drawsConflict(card) && (card.particles ?? []).length === 2;
}

/** True when the card draws its conflict's claims, one box per side. */
function drawsConflict(card: CurationCard): boolean {
  return Boolean(card.conflict && (card.conflict.a || card.conflict.b));
}

/**
 * A restatement card whose copy is the retracted claim word for word: whether
 * it is the same claim is settled, so dismiss says the claim holds where the
 * copy is stated, not that it is a different claim.
 */
function restatesVerbatim(card: CurationCard): boolean {
  return card.kind === "retracted_restatement" && card.restates_verbatim === true;
}

const VERBATIM_DISMISS_LABEL = "Holds here";
const VERBATIM_DISMISS_HINT =
  "The retraction does not apply to this copy: the claim holds where it is stated. Hides the card for good; a later copy gets a card of its own.";

/** A gesture's label on this card: a verbatim restatement words its dismiss. */
function labelOf(gesture: string, card: CurationCard): string {
  if (gesture === "dismiss" && restatesVerbatim(card)) return VERBATIM_DISMISS_LABEL;
  return gestureLabel(gesture, card.kind ?? "");
}

/** A gesture's hint on this card: a retired-value record words its own. */
function hintOf(gesture: string, card: CurationCard): string {
  const kind = card.kind ?? "";
  if (gesture === "dismiss" && restatesVerbatim(card)) return VERBATIM_DISMISS_HINT;
  const retired = card.retired_value;
  const own = retired ? retiredValueHint(gesture, retiredRuling(retired.retirement)) : undefined;
  return own ?? gestureHint(gesture, kind);
}

function action(gesture: string, kind: string, primary: string | null, card?: CurationCard): ActionView {
  const avail = gestureAvailability(gesture, kind);
  const out: ActionView = {
    gesture,
    label: card ? labelOf(gesture, card) : gestureLabel(gesture, kind),
    hint: card ? hintOf(gesture, card) : gestureHint(gesture, kind),
    primary: gesture === primary,
    danger: isDangerGesture(gesture),
    enabled: avail.kind === "v1",
  };
  if (avail.kind === "deferred") out.note = avail.pdr ? `${avail.note} (${avail.pdr})` : avail.note;
  return out;
}

/**
 * True when every belief of a source card is briefed and assigned here. A
 * card that folds its others is done once every suggested belief is, while
 * the fold is closed.
 */
function allAssigned(card: CurationCard, opts: ViewOptions): boolean {
  if (card.kind !== "subjectless_source" || !opts.assigned) return false;
  const briefs = card.particles ?? [];
  const ids = card.particle_ids ?? [];
  if (foldsOthers(card) && !opts.others) {
    const briefed = new Set(briefs.map((b) => b.particle_id));
    return suggestedIds(card).every((id) => briefed.has(id) && id in opts.assigned!);
  }
  return briefs.length > 0 && ids.length === briefs.length && briefs.every((b) => b.particle_id in opts.assigned!);
}

/**
 * How many claims a duplicates card holds: each linked set once, every other
 * belief alone. A split or a dismiss rules on these, never on part of a set.
 */
export function groupClaimCount(card: CurationCard): number {
  const setOf = new Map<string, string[]>();
  for (const set of card.linked_sets ?? []) for (const pid of set) setOf.set(pid, set);
  const seen = new Set<string>();
  let n = 0;
  for (const pid of card.particle_ids ?? []) {
    if (seen.has(pid)) continue;
    for (const member of setOf.get(pid) ?? [pid]) seen.add(member);
    n += 1;
  }
  return n;
}

/**
 * The gestures the card itself offers. A source card that folds its others
 * offers `dismiss` only while they are open, since it rules on them alone.
 * A duplicates card of two claims offers no `split`: it would
 * record the same ruling as Not duplicates, and two buttons for one ruling
 * left the owner unsure which to press (2026-12-07).
 */
function offeredOf(card: CurationCard, opts: ViewOptions): string[] {
  let offered = card.suggested_gestures ?? [];
  if (card.kind === "duplicate_group" && groupClaimCount(card) <= 2) {
    offered = offered.filter((g) => g !== "split");
  }
  if (!foldsOthers(card)) return offered;
  const rest = offered.filter((g) => g !== "dismiss");
  return opts.others && otherIds(card).length > 0 ? ["dismiss", ...rest] : rest;
}

function nextCardAction(): ActionView {
  return { gesture: NEXT_CARD, label: NEXT_CARD_LABEL, hint: "", primary: true, danger: false, enabled: true };
}

/** The card's own actions; none in read-only mode. */
function actionsOf(card: CurationCard, opts: ViewOptions): ActionView[] {
  if (opts.readOnly) return [];
  const offered = offeredOf(card, opts);
  const kind = card.kind ?? "";
  // The suggestions are the card's question: no card gesture leads there.
  const primary = foldsOthers(card) ? null : primaryGesture(kind, offered);
  return offered.map((g) => {
    const out = action(g, kind, primary, card);
    return g === "dismiss" && foldsOthers(card) ? { ...out, hint: OTHERS_DISMISS_HINT } : out;
  });
}

function helpOf(card: CurationCard, opts: ViewOptions): HelpRow[] {
  if (opts.readOnly) return [];
  const kind = card.kind ?? "";
  return offeredOf(card, opts)
    .filter((g) => gestureAvailability(g, kind).kind === "v1")
    .map((g) => ({
      label: labelOf(g, card),
      hint: g === "dismiss" && foldsOthers(card) ? OTHERS_DISMISS_HINT : hintOf(g, card),
    }))
    .filter((row) => row.hint);
}

function linkText(text: string): LinkText {
  return { text, linkable: /^https?:\/\//.test(text) };
}

function refsOf(card: CurationCard, opts: ViewOptions): RefBlock[] {
  const out: RefBlock[] = [];
  const briefs = card.particles ?? [];
  const ids = card.particle_ids ?? [];
  if (card.conflict && drawsConflict(card)) {
    // A contested card is about one side; a conflict card is the record itself.
    const flagged = card.kind === "contested" ? ids : [];
    // A retired-value record holds a retired claim and its restatement.
    const names = card.retired_value ? { A: "Retired claim", B: "Restatement" } : undefined;
    out.push(...conflictRefs(card.conflict, flagged, names));
  } else if (briefs.length > 0) {
    const source = card.kind === "subjectless_source";
    const group = card.kind === "duplicate_group";
    const linked = new Map<string, string[]>();
    for (const set of card.linked_sets ?? []) for (const pid of set) linked.set(pid, set);
    // A demotion card holds (retired, replacement): each box says which it is.
    const sides = drawsDemotion(card)
      ? ["Retired", "Replacement"]
      : card.kind === "retracted_restatement" && briefs.length === 2
        ? ["Restatement", "Retracted claim"]
        : // The card's gestures act on its first claim.
          card.kind === "contradiction" && briefs.length === 2
          ? ["This claim", "Contradicting claim"]
          : null;
    // a source card with suggested beliefs draws those, and the
    // others only once the operator opens the line they are folded under.
    const fold = source && foldsOthers(card);
    const suggested = new Set(fold ? suggestedIds(card) : []);
    const others = fold ? otherIds(card).length : 0;
    const rows = fold
      ? [
          ...briefs.filter((b) => suggested.has(b.particle_id)),
          ...(opts.others ? briefs.filter((b) => !suggested.has(b.particle_id)) : []),
        ]
      : briefs;
    const foldLine: RefBlock | null = others > 0 ? { type: "others", label: othersText(others), open: !!opts.others } : null;
    let foldDrawn = false;
    const page = source && opts.page && opts.page.size > 0 ? opts.page : null;
    const size = page?.size ?? rows.length;
    // A start past the end (beliefs resolved away) shows the last page.
    const start = page ? Math.max(0, Math.min(page.start, Math.floor((rows.length - 1) / Math.max(size, 1)) * size)) : 0;
    const shown = page ? rows.slice(start, start + size) : rows;
    for (const [i, b] of shown.entries()) {
      if (foldLine && !foldDrawn && !suggested.has(b.particle_id)) {
        // The line sits over the first of the others on the page.
        out.push(foldLine);
        foldDrawn = true;
      }
      if (sides) out.push({ type: "side", label: sides[i], flagged: false });
      if (group) {
        // the survivor, and the members an earlier merge linked.
        const set = linked.get(b.particle_id);
        const label =
          b.particle_id === card.survivor_id
            ? "Survivor"
            : set
              ? `Linked with ${set.filter((p) => p !== b.particle_id).map((p) => p.slice(0, 8)).join(", ")}`
              : "";
        if (label) out.push({ type: "side", label, flagged: false });
      }
      const block: RefBlock = { type: "brief", brief: briefView(b), flagged: false };
      const mark = source ? opts.assigned?.[b.particle_id] : undefined;
      if (mark !== undefined) {
        block.assigned = markText(mark);
        // Linked here: the suggestion is answered, so its line is not drawn.
        delete block.brief.suggested;
      }
      if (source && !opts.readOnly) {
        const gestures =
          mark !== undefined
            ? assignedGestures(mark)
            : (b.suggested_subjects ?? []).length > 0
              ? SUGGESTED_MEMBER_GESTURES
              : MEMBER_GESTURES;
        block.actions = gestures.map((g) => action(g, "no_subject", null));
      }
      // a subjectless belief not yet assigned takes the store's
      // nearest subjects as buttons, on a source card and on its own card.
      const takesSubjects =
        !opts.readOnly && mark === undefined && (source || card.kind === "no_subject") && (b.subject_labels ?? []).length === 0;
      if (takesSubjects) {
        block.row = true;
        const found = opts.nearby?.[b.particle_id];
        const subjects = found ? nearbySubjects(found, b.suggested_subjects ?? []) : [];
        if (subjects.length) block.subjects = subjects;
      }
      out.push(block);
    }
    if (page && rows.length > size) {
      out.push({
        type: "pager",
        text: pageText(start + 1, start + shown.length, rows.length),
        start,
        size,
        previous: start > 0,
        next: start + size < rows.length,
      });
    }
    if (fold) {
      // More suggested beliefs than the queue briefs: the whole card has them.
      const more = suggested.size - briefs.filter((b) => suggested.has(b.particle_id)).length;
      if (more > 0) out.push({ type: "show-all", label: `Show all ${suggested.size} suggestions (${more} more)` });
      if (foldLine && !foldDrawn) out.push(foldLine);
    }
    const more = ids.length - briefs.length;
    if (((source && !fold) || group) && more > 0) {
      out.push({ type: "show-all", label: `Show all ${ids.length} (${more} more)` });
    }
  } else if (ids.length > 0) {
    out.push({ type: "ids", text: `particles: ${ids.join(", ")}` });
  }
  for (const classes of card.prior_rulings ?? []) {
    // a cut a later claim has bridged; no merge may cross it.
    const cut = classes.map((c) => c.map((p) => p.slice(0, 8)).join(", ")).join(" | ");
    out.push({ type: "note", text: `Ruled earlier as different claims: ${cut}` });
  }
  // A demotion card's retirement record: both ids, the event that retired the
  // claim, the rung that decided it and the source dates it compared. The
  // engine words the lines; an older engine sends none. The record is rarely
  // needed, so it is folded away, and its two ids link to their claims.
  const record = card.demotion?.notes ?? [];
  if (card.demotion && record.length > 0) {
    const named = [card.demotion.retired_id, card.demotion.replacement_id];
    out.push({
      type: "details",
      summary: RETIREMENT_DETAILS_SUMMARY,
      lines: record.map((text) => textParts(text, named)),
    });
  }
  if (card.verdict) out.push({ type: "verdict", text: verdictText(card.verdict) });
  if (card.scope_note) out.push({ type: "note", text: card.scope_note });
  // what this claim alone holds on, where a stitch card offers a link.
  if (card.stake_note) out.push({ type: "note", text: `${card.stake_note} Stitch card: ${card.stake_card ?? ""}` });
  if (card.source_note) out.push({ type: "note", text: card.source_note });
  if (card.corpus_url) {
    if (out.length) out.push({ type: "break" });
    out.push({ type: "url", url: linkText(card.corpus_url) });
  }
  return out;
}

/** One belief: the claim, a meta line, the reason, the source. */
export function briefView(b: ParticleBrief): BriefView {
  const out: BriefView = {
    particleId: b.particle_id,
    linkLabel: particleLinkLabel(b.particle_id),
    claim: b.content ?? "",
  };
  const bits: string[] = [];
  const subjects = b.subject_labels ?? [];
  if (subjects.length) bits.push(subjects.join(", "));
  if (typeof b.effective_confidence === "number") bits.push(`conf ${b.effective_confidence.toFixed(2)}`);
  if (b.status) bits.push(statusText(b.status, b.status_reason));
  if (b.asserted_at) bits.push(`asserted ${String(b.asserted_at).slice(0, 10)}`);
  if (b.observer_scope) bits.push(`in view: ${scopeText(b.observer_scope)}`);
  // on an unexamined card, how many sessions were shown it.
  if (typeof b.exposure_sessions === "number") {
    const last = b.last_exposed_at ? `, last ${String(b.last_exposed_at).slice(0, 10)}` : "";
    bits.push(`shown to ${b.exposure_sessions} sessions${last}`);
  }
  if (bits.length) out.meta = bits.join(" · ");
  const note = reasonNote(b.status_reason);
  if (note) out.reason = `${note[0].toUpperCase()}${note.slice(1)}.`;
  if (b.source_uri) out.source = linkText(b.source_uri);
  // A linked belief has no suggestion: the engine sends one only for a subjectless belief.
  const suggested = subjects.length ? [] : (b.suggested_subjects ?? []);
  if (suggested.length) out.suggested = suggested.map(suggestedText);
  return out;
}

/** Which projects see a belief; the engine omits it on an unscoped store. */
export function scopeText(s: ObserverScopeBrief): string {
  if (s.widened || s.kind === "global") {
    return s.widened && s.kind !== "global" ? "every project (widened)" : "every project";
  }
  if (s.kind === "projects") return (s.projects ?? []).join(", ");
  return `no project (${s.kind})`;
}

/** Both sides of an INCONSISTENCY, labelled A and B as the resolve form names them, unless `names` says otherwise. */
function conflictRefs(
  conflict: ConflictBrief,
  flaggedIds: string[],
  names: Record<"A" | "B", string> = { A: "Claim A", B: "Claim B" },
): RefBlock[] {
  const out: RefBlock[] = [];
  const sides: [string, ParticleBrief | null | undefined][] = [
    [names.A, conflict.a],
    ...(conflict.further_a ?? []).map((b): [string, ParticleBrief] => [names.A, b]),
    [names.B, conflict.b],
    ...(conflict.further_b ?? []).map((b): [string, ParticleBrief] => [names.B, b]),
  ];
  for (const [name, brief] of sides) {
    const flagged = !!brief && flaggedIds.includes(brief.particle_id);
    out.push({ type: "side", label: flagged ? `${name} · this card's belief` : name, flagged });
    if (brief) out.push({ type: "brief", brief: briefView(brief), flagged });
    else out.push({ type: "gone", text: "No longer in the store." });
  }
  return out;
}

/** The judge's advisory same-claim verdict on a duplicate pair. */
export function verdictText(v: DuplicateVerdict): string {
  const summary =
    v.verdict === "PARAPHRASE" ? "same claim — safe to merge" : v.verdict === "DISTINCT" ? "not a duplicate" : "unsure";
  return v.rationale ? `LLM: ${summary} — ${v.rationale}` : `LLM: ${summary}`;
}
