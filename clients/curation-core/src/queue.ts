/*
 * The queue's own words: its header, its empty states, its notices and the
 * kind filter. A batch is capped on purpose, so the
 * header names both the batch and the backlog it was cut from.
 */

import type { CurationQueueResponse } from "./schema.ts";

/** The card kinds the filter offers, in order; "" is every kind. */
export const KIND_FILTER = [
  "",
  "stale",
  "confidence_decay",
  "inconsistency",
  "contested",
  "contradiction",
  "retraction_cascade",
  "broken_provenance",
  "no_subject",
  "subjectless_source",
  "duplicate_group",
  // beliefs sessions keep being shown that nobody has examined.
  "unexamined_reliance",
  // subjects joined to the rest by one claim or none, with a link to offer.
  "stranded_region",
  "uncited_url",
  "failed_snapshots",
  // Listed only on request: the queue leaves this kind out (see onRequestText).
  "demotion",
];

/** The kinds whose filter label is the card's own title, not the kind's name. */
const KIND_FILTER_LABELS: Record<string, string> = {
  demotion: "retired as replaced",
};

export function kindFilterLabel(kind: string): string {
  return kind === "" ? "All kinds" : (KIND_FILTER_LABELS[kind] ?? kind.replace(/_/g, " "));
}

/**
 * How the reach rule divided the open cards, when the engine applied it: the
 * queue offers only awake cards, and every other open card is dormant until
 * a session reaches one of its beliefs.
 */
export interface ReachView {
  /** Every open card, awake and dormant. */
  open: number;
  /** The open cards the queue does not offer. */
  dormant: number;
  /** How far back a showing, a served result or a use counts, in days. */
  windowDays: number;
  /** Whether this batch lists the dormant cards. */
  listingDormant: boolean;
}

/** The reach view of a queue response, or null when the rule was not applied. */
export function reachView(resp: CurationQueueResponse, listingDormant: boolean): ReachView | null {
  const reach = resp.reach;
  if (!reach?.applied) return null;
  return {
    open: resp.open_count ?? 0,
    dormant: reach.dormant ?? 0,
    windowDays: reach.window_days ?? 0,
    listingDormant,
  };
}

/**
 * The backlog a batch was cut from, never less than the batch: the awake
 * cards under the reach rule (the dormant ones when listing those), and the
 * engine's `open_count` otherwise.
 */
export function backlogOf(
  resp: CurationQueueResponse,
  batch: number,
  listingDormant: boolean,
): number {
  const reach = resp.reach;
  if (!reach?.applied) return openCountOf(resp.open_count, batch);
  return Math.max((listingDormant ? reach.dormant : reach.awake) ?? 0, batch);
}

const cardsOf = (k: number): string => `${k.toLocaleString()} ${k === 1 ? "card" : "cards"}`;

/**
 * "Top 7 of 154 cards open, by leverage", or "7 cards open" for a whole
 * backlog. Under the reach rule the backlog is the awake (or dormant) cards
 * and the open count follows: "Top 7 of 89 awake cards (6,675 open), by leverage".
 */
export function queueHeader(batch: number, open: number, reach?: ReachView | null): string {
  if (reach) {
    const word = reach.listingDormant ? "dormant" : "awake";
    const all = `(${reach.open.toLocaleString()} open)`;
    return open > batch
      ? `Top ${batch.toLocaleString()} of ${open.toLocaleString()} ${word} ${open === 1 ? "card" : "cards"} ${all}, by leverage`
      : `${batch.toLocaleString()} ${word} ${batch === 1 ? "card" : "cards"} ${all}`;
  }
  return open > batch
    ? `Top ${batch.toLocaleString()} of ${cardsOf(open)} open, by leverage`
    : `${cardsOf(batch)} open`;
}

/** The backlog to show: the engine's `open_count`, never less than the batch. */
export function openCountOf(openCount: number | null | undefined, batch: number): number {
  return Math.max(openCount ?? 0, batch);
}

/** What an empty batch says. */
export function emptyText(open: number, reach?: ReachView | null): string {
  if (reach) {
    const word = reach.listingDormant ? "dormant" : "awake";
    if (open > 0) {
      return `Batch done. ${open.toLocaleString()} more ${word}, ranked below this batch. Refresh for the next batch.`;
    }
    if (reach.listingDormant) return "No dormant cards. Every open card is awake.";
    return reach.dormant > 0
      ? `No awake cards left. ${cardsOf(reach.dormant)} ${reach.dormant === 1 ? "remains" : "remain"} dormant.`
      : "Queue clear. Nothing to curate right now.";
  }
  return open > 0
    ? `Batch done. ${open} more open, ranked below this batch. Refresh for the next batch.`
    : "Queue clear. Nothing to curate right now.";
}

/** The line under the header that accounts for the dormant cards, or null with none. */
export function reachText(reach: ReachView | null): string | null {
  if (!reach || reach.dormant === 0) return null;
  const days = `${reach.windowDays.toLocaleString()} ${reach.windowDays === 1 ? "day" : "days"}`;
  const why = `no session was shown, served or used their beliefs in the last ${days}`;
  return reach.listingDormant
    ? `Dormant cards: ${why}. Each stays open and takes the same actions.`
    : `${cardsOf(reach.dormant)} dormant: ${why}.`;
}

/** The kinds listed only on request while no belief on the card has a suggested subject. */
const SUBJECTLESS_KINDS = ["no_subject", "subjectless_source"];

/**
 * The line that accounts for the cards the queue lists only on request, or
 * null with none. Such a card asks for no decision: the engine has already
 * acted (a claim retired as replaced is already retired), so the queue leaves
 * the kind out and the kind filter lists it. The subjectless kinds have a
 * line of their own (`subjectlessOnRequestText`).
 */
export function onRequestText(resp: CurationQueueResponse): string | null {
  const counted = Object.entries(resp.on_request ?? {})
    .filter(([kind, n]) => n > 0 && !SUBJECTLESS_KINDS.includes(kind))
    .sort(([a], [b]) => a.localeCompare(b));
  if (counted.length === 0) return null;
  const parts = counted.map(
    ([kind, n]) => `${n.toLocaleString()} “${kindFilterLabel(kind)}” ${n === 1 ? "card" : "cards"}`,
  );
  const total = counted.reduce((a, [, n]) => a + n, 0);
  // A kind a newer engine names is not in this client's filter, so the line
  // points at the filter only when it offers every kind counted.
  const listed = counted.every(([kind]) => KIND_FILTER.includes(kind));
  return (
    `${parts.join(", ")} ${total === 1 ? "is" : "are"} listed only on request: the engine has ` +
    "already acted, and a ruling records whether it was right." +
    (listed ? " Choose the kind in the filter to list them." : "")
  );
}

/**
 * The line that accounts for the subjectless cards the queue left out because
 * no belief on them has a suggested subject, or null with none.
 * Nothing is degraded while such a belief waits, and the store has nothing to
 * propose for it, so its card is listed when its kind is asked for.
 */
export function subjectlessOnRequestText(resp: CurationQueueResponse): string | null {
  const counts = resp.on_request ?? {};
  const total = SUBJECTLESS_KINDS.reduce((a, kind) => a + Math.max(counts[kind] ?? 0, 0), 0);
  if (total === 0) return null;
  return (
    `${total.toLocaleString()} ${total === 1 ? "card" : "cards"} of claims with no subject and no suggestion ` +
    `${total === 1 ? "is" : "are"} listed only on request. Choose the kind in the filter to list them.`
  );
}

/**
 * The line that accounts for the claims with no subject the collection left
 * off every card because they report only their session's moment, or null
 * with none. Each still opens by its own `no_subject` key;
 * `particles curate --session-bound` lists them.
 */
export function sessionBoundText(resp: CurationQueueResponse): string | null {
  const n = Math.max(resp.session_bound ?? 0, 0);
  if (n === 0) return null;
  return n === 1
    ? "1 claim that reports only its session's moment is not asked for a subject."
    : `${n.toLocaleString()} claims that report only their session's moment are not asked for a subject.`;
}

/** Every on-request line of a queue response, in the order a client prints them. */
export function onRequestLines(resp: CurationQueueResponse): string[] {
  return [onRequestText(resp), subjectlessOnRequestText(resp), sessionBoundText(resp)].filter(
    (line): line is string => line !== null,
  );
}

/** Why a reach rule that is switched on did not run on this queue, or null. */
export function reachNotAppliedText(resp: CurationQueueResponse): string | null {
  const reach = resp.reach;
  if (!reach || reach.applied) return null;
  if (reach.reason === "no_evidence") {
    return "Reach rule not applied: the store recorded no session exposure and no use in its window, so every open card is offered.";
  }
  if (reach.reason === "collection_predates_reach") {
    return "Reach rule not applied: the stored collection was built before the rule. Rebuild the queue to apply it.";
  }
  return null;
}

/**
 * Whether a dormant listing came back from a queue the rule did not divide.
 * No card is dormant then, so the caller drops the toggle and loads the
 * default queue in place of the empty list this response carries.
 */
export function dormantUnavailable(resp: CurationQueueResponse, listingDormant: boolean): boolean {
  return listingDormant && !resp.reach?.applied;
}

/** The toggle that lists the dormant cards. Offered only under the reach rule. */
export const DORMANT_LABEL = "Dormant cards";

export const LOADING_TEXT = "Building today's queue…";

export const LOADING_HINT =
  "The queue is computed fresh over the whole store, so a large store " +
  "can take a minute or two. You can switch tabs — the build keeps " +
  "running and the queue will be here when you come back.";

export const SEMANTIC_SKIPPED_TEXT =
  "Semantic finders unavailable (LLM error — check the engine's API key / credit balance). Showing structural cards only.";

export const DEFAULT_READ_ONLY_REASON = "This engine is read-only (belief writes disabled).";

/** The read-only notice, with the engine's own reason. */
export function readOnlyText(reason: string): string {
  return `${reason} Reviewing without write gestures.`;
}

/**
 * The key of an open conflict's own card, which
 * `GET /curation/cards/{key}` takes. A client that shows a conflict outside
 * the queue links to its card with this.
 */
export function conflictCardKey(inconsistencyId: string): string {
  return `inconsistency:${inconsistencyId}`;
}

/**
 * What the queue says when a card it was sent to is not open. The key comes
 * from a link, so the text never repeats it.
 */
export function cardNotOpenText(key: string): string {
  return key.startsWith("inconsistency:")
    ? "That conflict has no open card. It has been settled or closed."
    : "That card is not open. It has been resolved.";
}

export const SEMANTIC_LABEL = "Semantic finders";
export const REFRESH_LABEL = "Refresh";
export const HELP_SUMMARY = "What do these do?";
