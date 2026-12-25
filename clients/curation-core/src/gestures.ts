/*
 * Gesture → endpoint mapping.
 *
 * The single source of truth for which gestures a card offers, whether each is
 * v1-backed by a shipped endpoint or deferred (shown disabled with a note, NO
 * invented endpoint), and how the v1 ones map to UI intent. The PWA adds NO
 * operation logic — each v1 gesture is one authenticated call to an
 * already-shipped endpoint (dispatched in feed.ts). It is the phone-shaped twin
 * of `particles curate apply <gesture> <card-key>`.
 *
 * The curation write surface is closed, so the previously-deferred
 * gestures now have endpoints:
 *   - affirm → POST /curation/affirm (BELIEF_AFFIRMED); belief-snooze /
 *     belief-dismiss → POST /curation/snooze (CURATION_CARD_SNOOZED).
 *   - per-particle retract of an extracted/operator belief → operator
 *     POST /particles/{id}/retract; edit-as-supersede on an extracted belief →
 *     operator POST /particles/{id}/supersede.
 *   - assign-subject (NO_SUBJECT card) → POST /particles/{id}/subjects.
 *   - change-subject / undo-subject (a belief assigned here) →
 *     POST /particles/{id}/subjects/change and /subjects/undo.
 *   - accept-subject (a subjectless belief with a suggested subject) →
 *     POST /particles/{id}/subjects/accept. The batch relink is the
 *     CLI's (`particles subjects relink-gated`); no card offers it.
 *   - restore (DEMOTION card: the replacement was wrong) →
 *     POST /particles/{id}/restore.
 *   - accept / reject (PROPOSED_ABSTRACTION card) →
 *     POST /curation/abstraction.
 * Still deferred:
 *   - vouch — not offered at all. A one-tap agree or dissent is the operator's
 *     own stance toward the belief, and no surface records one yet.
 * The separate endorsement primitive it once
 *     waited on was declined.
 */

/** How the UI should treat a gesture button when it is rendered on a card. */
export type GestureAvailability =
  | { kind: "v1" }
  | { kind: "deferred"; note: string; pdr: string };

/**
 * Resolve the availability of a gesture name on a card of a given CardKind. The
 * gesture names come straight from the engine's `card.suggested_gestures`—
 * the PWA invents none. `dismiss` is v1 on every kind,
 * through the URL dismiss endpoint for uncited_url and the snooze endpoint
 * elsewhere. Only `accept` and `reject` depend on the card kind:
 * their route rules on a proposed generalization alone.
 */
export function gestureAvailability(
  gesture: string,
  kind: string,
): GestureAvailability {
  switch (gesture) {
    case "comment":
    case "resolve": // POST /review/{inconsistency_id}
    case "merge":
    case "split": // POST /curation/duplicate-group
    case "deposit":
    case "supersede":
    case "reindex":
      return { kind: "v1" };
    case "retract":
      // v1: operator per-particle retract (POST /particles/{id}/retract)
      // for an extracted belief, with whole-source retract as the
      // fallback when no belief id is on the card.
      return { kind: "v1" };
    case "assign-subject":
      return { kind: "v1" }; // POST /particles/{id}/subjects
    case "change-subject":
      return { kind: "v1" }; // POST /particles/{id}/subjects/change
    case "undo-subject":
      return { kind: "v1" }; // POST /particles/{id}/subjects/undo
    case "accept-subject":
      return { kind: "v1" }; // POST /particles/{id}/subjects/accept
    case "restore":
      return { kind: "v1" }; // POST /particles/{id}/restore
    case "retire":
      // POST /curation/unexamined: only that card retires members.
      if (kind === "unexamined_reliance") return { kind: "v1" };
      return UNKNOWN_GESTURE;
    case "merge-subjects":
    case "link-subject":
    case "separate":
      // POST /curation/stranded-region: only a stitch card offers them.
      if (kind === "stranded_region") return { kind: "v1" };
      return UNKNOWN_GESTURE;
    case "accept":
    case "reject":
      // POST /curation/abstraction. The route rules on a
      // proposed generalization only; on any other card the names are a
      // future engine's, drawn disabled like every unknown gesture.
      if (kind === "proposed_abstraction") return { kind: "v1" };
      return UNKNOWN_GESTURE;
    case "dismiss":
      // v1 both ways now: uncited_url via POST /corpus/links/dismiss, belief
      // cards via POST /curation/snooze (permanent dismiss).
      return { kind: "v1" };
    case "affirm":
      return { kind: "v1" }; // POST /curation/affirm
    case "snooze":
      return { kind: "v1" }; // POST /curation/snooze
    case "vouch":
      // The note is shown to the curator, so it names no decision record:
      // the tracking row is in the header comment above.
      return {
        kind: "deferred",
        note: "Recording your own agreement with a belief is not available yet",
        pdr: "",
      };
    default:
      return UNKNOWN_GESTURE;
  }
}

/**
 * An unknown gesture from a future engine: rendered disabled rather than
 * guessing an endpoint.
 */
const UNKNOWN_GESTURE: GestureAvailability = {
  kind: "deferred",
  note: "Not supported by this client version",
  pdr: "",
};

/** The dominant safe gesture to surface as the primary swipe, per kind. */
export function primaryGesture(kind: string, offered: string[]): string | null {
  // Prefer the cheapest card-resolving gesture that has a v1 backing; fall back
  // to the first v1-backed gesture offered.
  const preference: Record<string, string[]> = {
    stale: ["affirm", "supersede", "retract"],
    confidence_decay: ["affirm", "supersede"],
    // an open conflict is its own card, cleared by resolving it.
    inconsistency: ["resolve"],
    // A contested card now fires only on an observer signal; an older engine
    // may still send `comment` for its conflict.
    contested: ["comment", "affirm"],
    contradiction: ["supersede", "retract"],
    retraction_cascade: ["supersede", "retract"],
    broken_provenance: ["supersede", "retract"],
    // "Link suggested" writes at once, so it is never the swipe:
    // a swipe still opens the Assign form, where the operator confirms.
    no_subject: ["assign-subject", "supersede", "retract"],
    // one card per source; each belief keeps its own gestures.
    subjectless_source: ["dismiss"],
    duplicate_pair: ["merge"],
    duplicate_group: ["merge"],
    // affirm opens a form over the members shown; nothing is sent unchecked.
    unexamined_reliance: ["affirm"],
    // A merge or link writes, so it is never the swipe.
    stranded_region: ["snooze"],
    // Accept asserts a new belief, so it is never the swipe.
    proposed_abstraction: ["snooze"],
    uncited_url: ["deposit", "dismiss"],
    failed_snapshots: ["reindex"],
  };
  const prefs = preference[kind] ?? [];
  for (const g of prefs) {
    if (offered.includes(g) && gestureAvailability(g, kind).kind === "v1") {
      return g;
    }
  }
  for (const g of offered) {
    if (gestureAvailability(g, kind).kind === "v1") return g;
  }
  return null;
}

/**
 * Human label for a gesture button. `comment` is the engine's name for the
 * gesture that resolves an INCONSISTENCY (`POST /review/{id}`), so it is
 * labelled for what it does, not what it was once imagined to be.
 */
export function gestureLabel(gesture: string, kind = ""): string {
  if (kind === "contested" && gesture === "affirm") return "Stands anyway";
  // On a demotion card each gesture is a ruling on the replacement, not on
  // one belief: affirm says it was right, dismiss that both claims
  // hold, restore that it was wrong. The generic "Still true" read as the
  // opposite ruling.
  if (kind === "demotion" && gesture === "affirm") return "Replacement is right";
  if (kind === "demotion" && gesture === "dismiss") return "Both hold";
  if (kind === "demotion" && gesture === "restore") return "Replacement is wrong";
  if (kind === "retracted_restatement" && gesture === "dismiss") return "Different claim";
  // On a duplicates card dismiss is a ruling that the beliefs are different
  // claims, kept for good; "Dismiss" read as hiding the card until it comes
  // back.
  if ((kind === "duplicate_group" || kind === "duplicate_pair") && gesture === "dismiss") return "Not duplicates";
  if (kind === "unexamined_reliance" && gesture === "affirm") return "Read, right…";
  if (kind === "unexamined_reliance" && gesture === "retire") return "Retract several…";
  if (kind === "unexamined_reliance" && gesture === "supersede") return "Edit one…";
  if (kind === "unexamined_reliance" && gesture === "retract") return "Retract one…";
  const labels: Record<string, string> = {
    affirm: "Still true",
    snooze: "Snooze",
    dismiss: "Dismiss",
    comment: "Resolve…",
    resolve: "Resolve…",
    merge: "Merge",
    split: "Split off",
    deposit: "Deposit",
    supersede: "Edit",
    retract: "Retract",
    reindex: "Reindex",
    "assign-subject": "Assign subject",
    "change-subject": "Change subject",
    "undo-subject": "Undo",
    "accept-subject": "Link suggested",
    restore: "Restore",
    "merge-subjects": "Merge subjects…",
    "link-subject": "Link subject…",
    separate: "Separate",
    accept: "Accept",
    reject: "Reject",
    vouch: "Vouch",
  };
  return labels[gesture] ?? gesture;
}

/**
 * One line saying what a gesture does, in the curator's terms. The web twin
 * of the CLI's per-gesture help (`describe_gesture` in the engine), phrased
 * for buttons rather than flags. Empty for a gesture with nothing to add.
 */
export function gestureHint(gesture: string, kind = ""): string {
  const byKind: Record<string, string> = {
    "inconsistency:resolve":
      "Settle the conflict: keep one side, keep both, or discard both.",
    "inconsistency:snooze": "Decide later. Hides the card for a while; the conflict stays open.",
    "contested:comment":
      "Settle the conflict: keep one side, keep both, discard both, or defer.",
    "contested:affirm":
      "This belief stands despite the disagreement. Hides the card for good; a conflict it is in keeps its own card.",
    "duplicate_pair:dismiss": "They are different claims. A lasting ruling: hides the card for good.",
    "duplicate_group:merge":
      "The checked members are one claim. Links them; every belief stays active. An answer shows whichever ranks highest, so check only members that state the whole claim.",
    "duplicate_group:split":
      "Separates the checked beliefs from the unchecked ones; the two sides are never grouped together again. Leave at least one unchecked.",
    "duplicate_group:dismiss":
      "None of these are the same claim. A lasting ruling: they are never grouped with each other again, and a later belief that joins one of them is asked about with it.",
    "contradiction:supersede":
      "Replace this claim with a corrected one. The contradicting claim is unchanged.",
    "contradiction:retract": "This claim is wrong. Retracts it; the contradicting claim stays.",
    "uncited_url:dismiss": "Not worth depositing. Stops suggesting this URL.",
    "subjectless_source:dismiss":
      "These beliefs can stand without a subject. Hides the card for good.",
    "demotion:affirm": "The replacement was right. Hides the card for good.",
    "demotion:dismiss":
      "Both claims hold. Hides the card for good. The retired claim stays retired: restoring it as well is `particles particle restore --replacement holds`.",
    "demotion:restore":
      "The retirement was wrong. The retired claim becomes active again as a new belief, and the replacement is retracted.",
    "retracted_restatement:retract":
      "It is the claim you retracted. Retracts this belief too, naming the claim it restates.",
    "unexamined_reliance:affirm":
      "You read the checked beliefs and they are right. Records that for each, for good; a later belief from this source is asked about again.",
    "unexamined_reliance:retire":
      "You read the checked beliefs and none is worth keeping. Shows what it would retract and why, then retracts them with your reason. A restore returns one.",
    "unexamined_reliance:supersede": "Replace one of these beliefs with a corrected one.",
    "unexamined_reliance:retract": "One of these beliefs is wrong. Retracts it.",
    "stranded_region:merge-subjects":
      "The two subjects are one entity. Merges the stranded subject into the other; its beliefs and names move with it. Undoable.",
    "stranded_region:link-subject":
      "The belief is about the subject it names. Links it, keeping its other subjects. Undoable.",
    "stranded_region:separate":
      "These subjects are about something the rest of the store does not hold. A lasting ruling; a new subject in the region brings the card back.",
    "stranded_region:snooze": "Decide later. Hides the card for a while.",
    "retracted_restatement:dismiss":
      "It is a different claim, or it should stand. Hides the card for good; a later copy gets a card of its own.",
  };
  const generic: Record<string, string> = {
    affirm: "The belief is still correct. Records that and hides the card for good.",
    snooze: "Decide later. Hides the card for a while.",
    dismiss: "Not a real problem. Hides the card for good.",
    comment: "Resolve the underlying conflict.",
    resolve: "Resolve the conflict.",
    merge: "Same claim stated twice. Links the two; both stay active.",
    deposit: "Fetch the URL into the corpus for extraction.",
    supersede: "Replace the belief with a corrected one.",
    retract: "The belief is wrong. Retracts it.",
    reindex: "Re-extract the failed snapshots.",
    "assign-subject": "Attach the belief to a subject.",
    "change-subject": "Replace the subject you assigned. Only that link changes.",
    "undo-subject": "Take back your last subject change on this belief.",
    "accept-subject": "Attach the suggested subject. Nothing else changes.",
    restore: "Make the retired claim active again as a new belief.",
    accept: "The generalization is faithful. Asserts it as a derived belief linked to these specifics.",
    reject: "The generalization is wrong or unhelpful. Discards it; it is not proposed again.",
  };
  return byKind[`${kind}:${gesture}`] ?? generic[gesture] ?? "";
}

/** Gestures whose CSS should mark them destructive. */
export function isDangerGesture(gesture: string): boolean {
  return gesture === "retract";
}

/** The ruling "keep" leaves standing on a retired-value record, by how claim A was retired. */
const RETIRED_RULINGS: Record<string, string> = {
  retracted: "the retraction",
  superseded: "the replacement",
  reviewed: "that ruling",
};

/** "the retraction", "the replacement", …, for a card's `retired_value.retirement`. */
export function retiredRuling(retirement: string | null | undefined): string {
  return RETIRED_RULINGS[retirement ?? ""] ?? "the earlier ruling";
}

/**
 * The hint a retired-value card gives a gesture in place of the
 * conflict wording, or undefined to keep the kind's own.
 */
export function retiredValueHint(gesture: string, ruling: string): string | undefined {
  const hints: Record<string, string> = {
    resolve: `Keep ${ruling}, or restore the claim.`,
    snooze: "Decide later. Hides the card for a while; the restatement stays held.",
  };
  return hints[gesture];
}
