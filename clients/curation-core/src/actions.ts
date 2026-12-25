/*
 * The steps behind each curation action, and the calls they make.
 *
 * `perform` runs one action to its end. When it needs something from the
 * operator (a revised claim, a resolution, a confirmation) it hands the
 * client's `ask` a `Form`: plain data the client draws as a sheet, a pane
 * section or a dialog, and answers with the field values, or null for
 * cancel. The forms, their wording and the requests are the same for every
 * client.
 */
import type {
  AbstractionGestureRequest,
  ConflictBrief,
  CurationCard,
  ParticleBrief,
  ResolutionAction,
  Subject,
  SubjectSuggestionItem,
  SuggestedSubject,
  UnexaminedRetireLine,
} from "./schema.ts";
import { ApiError } from "./errors.ts";
import type { CurationClient } from "./client.ts";
import { primaryGesture, retiredRuling } from "./gestures.ts";
import { isQuarantined, reasonNote, statusText } from "./status.ts";
import { type AssignedMark, NEARBY_LIMIT, foldsOthers, groupClaimCount, otherIds } from "./view.ts";

/** One option of a `choice` field: the submitted value, a label, what it does. */
export interface ChoiceOption {
  value: string;
  label: string;
  detail?: string;
}

export interface FormField {
  name: string;
  label: string;
  /**
   * `subject` is a text field with a list of matching subjects under it: the
   * client calls `searchSubjects` as the operator types, and a pick submits
   * the subject's id, while typed text submits a name the engine resolves.
   *
   * `choices` is a list of options any number of which may be checked; it
   * submits the checked values joined by commas, and `value` names the ones
   * checked at first the same way.
   */
  type: "text" | "textarea" | "choice" | "choices" | "subject";
  placeholder?: string;
  value?: string;
  options?: ChoiceOption[];
  /**
   * On a `subject` field, the belief the subject is for. The client lists
   * `suggestSubjects` for it under the field, under `SUBJECT_SUGGESTED`,
   * while the typed text is shorter than `SUBJECT_SEARCH_MIN`.
   */
  particleId?: string;
  /**
   * The form cannot be confirmed while this field is empty (no text, or no
   * option checked): the client keeps the form open, with what was entered,
   * and says `requiredText` at the field.
   */
  required?: boolean;
}

/** What a client says at a required field left empty. */
export const REQUIRED_FIELD = "Needed before you continue.";
/** The same, at a required list with nothing checked. */
export const REQUIRED_CHOICE = "Check at least one.";

/** What a client says at `field` when it is required and empty. */
export function requiredText(field: Pick<FormField, "type">): string {
  return field.type === "choice" || field.type === "choices" ? REQUIRED_CHOICE : REQUIRED_FIELD;
}

/** The required fields of a form that `values` leaves empty, by name. */
export function missingRequired(form: Form, values: Record<string, string>): string[] {
  return (form.fields ?? []).filter((f) => f.required && !(values[f.name] ?? "").trim()).map((f) => f.name);
}

/** What the operator is asked; a form with no fields is a yes/no confirmation. */
export interface Form {
  title: string;
  message?: string;
  /**
   * The claim the form acts on. A client whose form covers the card shows
   * it; one that draws the form under the card's claim leaves it out.
   */
  about?: string;
  fields?: FormField[];
  confirmLabel?: string;
}

/** Field values on confirm, by name; null on cancel. */
export type Answer = Record<string, string> | null;

export interface ActionContext {
  client: CurationClient;
  ask: (form: Form) => Promise<Answer>;
  /** Recorded on a conflict resolution; resolving needs one. */
  reviewerId: string;
  /**
   * The mark this client keeps on the belief the action is for, when it
   * assigned that belief a subject in this card visit. Change subject and
   * Undo act on it.
   */
  mark?: AssignedMark;
  /**
   * The subject a row's button named. With it, assign-subject
   * asks nothing and sends the write its form would send for that subject.
   */
  pick?: { subjectId: string; name: string };
}

/** How an action ended, when it did not fail. */
export interface ActionResult {
  /** The card left the backlog. False: it stays (cancelled, or nothing to do). */
  resolved: boolean;
  /** Something to tell the operator, when the action could not run. */
  notice?: string;
  /** The subject's name, when the action assigned one. */
  assigned?: string;
  /**
   * The belief's mark after the action: a new one after an assign or a
   * change, the one it replaced after an Undo, and null when an Undo left the
   * belief with no subject. Undefined: the action set no mark.
   */
  mark?: AssignedMark | null;
  /**
   * What the engine would link the belief to now, when it refused an accept
   * because that is not what the card showed. Empty: the belief
   * has no suggestion any more. The client redraws the belief with it.
   */
  suggested?: SuggestedSubject[];
  /**
   * The beliefs a `dismiss` named on a source card that keeps its suggested
   * beliefs. The card stays: the client takes these off it
   * (`withoutOthers`) and draws it again.
   */
  dismissed?: string[];
  /**
   * The card as the engine serves it now, when the action ruled on some of
   * an `unexamined_reliance` card's members and the rest stay on it (
   * §4). The card has not left the backlog: the client draws this in its place.
   */
  card?: CurationCard;
}

/** What a client shows when a subject write met links another write had moved. */
export const RELOAD_CARD = "Reload the card to see the belief's subjects.";
export const SUBJECTS_MOVED_NOTICE = `This belief's subjects changed since this card was loaded. ${RELOAD_CARD}`;

/** What a client shows when the engine refused an accept because the suggestion had moved. */
export const SUGGESTION_MOVED_NOTICE = "The suggested subject changed since this card was loaded. Nothing was linked; the card now shows the current suggestion.";
export const SUGGESTION_GONE_NOTICE = "This belief no longer has a suggested subject. Nothing was linked.";

/**
 * What a client says after an accept on a card that then leaves the stack,
 * where no row is left to carry Undo.
 */
export function acceptedNotice(particleId: string, mark: AssignedMark): string {
  const undo = mark.eventId ? ` Undo: particles particle undo-subject ${particleId.slice(0, 8)} ${mark.eventId}` : "";
  return `Linked to ${mark.subject}.${undo}`;
}

/** What the restore gesture asks before it writes. */
export const RESTORE_TITLE = "Restore the retired claim";
export const RESTORE_MESSAGE =
  "The retired claim becomes active again as a new belief, and the replacement is retracted (ACTIVE → RETRACTED). " +
  "The retirement stays on record.";

/** What the reject gesture on a proposed generalization asks before it writes. */
export const REJECT_TITLE = "Reject the generalization";
export const REJECT_MESSAGE =
  "The generalization is discarded and is not proposed again. The specifics under it stay as they are.";

/** What a client says when the engine is older than the accept and reject route. */
export const ABSTRACTION_ROUTE_MISSING_NOTICE =
  "This engine cannot accept or reject a generalization yet. Update the engine, or snooze the card.";

const KEPT: ActionResult = { resolved: false };
const DONE: ActionResult = { resolved: true };

async function confirm(ctx: ActionContext, title: string, message: string, confirmLabel: string): Promise<boolean> {
  return (await ctx.ask({ title, message, confirmLabel })) !== null;
}

/**
 * Send one ruling on a proposed generalization. An engine from before the
 * route answers 404: nothing was written, and the card stays with a notice.
 */
async function ruleOnAbstraction(client: CurationClient, req: AbstractionGestureRequest): Promise<ActionResult> {
  try {
    await client.ruleOnAbstraction(req);
  } catch (e) {
    if (e instanceof ApiError && e.status === 404) return { resolved: false, notice: ABSTRACTION_ROUTE_MISSING_NOTICE };
    throw e;
  }
  return DONE;
}

/**
 * Run one gesture on one card. Throws `ApiError` for an engine failure; a
 * client reports it with `failureOf`.
 */
export async function perform(gesture: string, card: CurationCard, ctx: ActionContext): Promise<ActionResult> {
  const client = ctx.client;
  const ids = card.particle_ids ?? [];
  if (card.kind === "unexamined_reliance") {
    if (gesture === "affirm" || gesture === "retire") return ruleOnUnexamined(gesture, card, ctx);
    if ((gesture === "supersede" || gesture === "retract") && ids.length > 1) {
      // each member is ruled on alone.
      const one = await pickUnexaminedMember(gesture, card, ctx);
      if (!one) return KEPT;
      const result = await perform(gesture, { ...card, particle_ids: [one] }, ctx);
      return result.resolved ? { ...result, ...(await afterMembers(card, [one], ctx)) } : result;
    }
  }
  if (card.kind === "stranded_region") {
    if (gesture === "merge-subjects" || gesture === "link-subject" || gesture === "separate") {
      return ruleOnRegion(gesture, card, ctx);
    }
  }
  switch (gesture) {
    case "resolve":
    case "comment":
      // `comment` is the name an engine before 1.162 sends for the same thing.
      return resolveConflict(card, ctx);
    case "merge": {
      if (card.kind === "duplicate_group") return ruleOnGroup("merge", card, ctx);
      if (ids.length < 2) return KEPT;
      await client.link(ids[0], ids[1]);
      return DONE;
    }
    case "split":
      return ruleOnGroup("split", card, ctx);
    case "deposit": {
      // The engine fetches the cited URL itself, which is what clears the card;
      // a manual paste is the fallback when it cannot (HTTP 400).
      if (card.corpus_url) {
        try {
          await client.depositUrl(card.corpus_url);
          return DONE;
        } catch (e) {
          if (!(e instanceof ApiError && e.kind === "http")) throw e;
        }
      }
      const out = await ctx.ask({
        title: "Deposit a source",
        message: card.corpus_url
          ? `The engine couldn't fetch ${card.corpus_url}. Paste its content to deposit it manually.`
          : "Paste source text to deposit.",
        fields: [{ name: "text", label: "Source text", type: "textarea" }],
        confirmLabel: "Deposit",
      });
      if (!out || !out.text) return KEPT;
      await client.depositText(out.text);
      return DONE;
    }
    case "supersede": {
      if (ids.length === 0) return KEPT;
      const out = await ctx.ask({
        title: "Edit (supersede)",
        message: "An edit is a supersession. The old belief is retired and this replaces it.",
        fields: [
          { name: "content", label: "Revised claim", type: "textarea" },
          { name: "subjects", label: "Subjects (comma-separated)", type: "text" },
          { name: "confidence", label: "Confidence (0–1)", type: "text", value: "0.8" },
          { name: "reason", label: "Reason", type: "text", value: "curation edit" },
        ],
        confirmLabel: "Supersede",
      });
      if (!out || !out.content) return KEPT;
      await client.operatorSupersede(ids[0], {
        content: out.content,
        subject_names: (out.subjects || "")
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean),
        confidence: Number(out.confidence) || 0.8,
        reason: (out.reason || "").trim() || "curation edit",
      });
      return DONE;
    }
    case "assign-subject": {
      if (ids.length === 0) return KEPT;
      if (ctx.pick) {
        // A row's subject button: the same write, with nothing to ask.
        const written = await client.assignSubject(ids[0], { subject_id: ctx.pick.subjectId });
        return {
          resolved: true,
          assigned: ctx.pick.name,
          mark: markOf(ctx.pick.name, written?.subject_id ?? ctx.pick.subjectId, written?.event_id),
        };
      }
      const claim = (card.particles ?? []).find((p) => p.particle_id === ids[0])?.content;
      const out = await ctx.ask({
        title: "Assign subject",
        message: "Attach a subject to this claim. Its confidence and provenance stay as they are; only the subject link is added.",
        ...(claim ? { about: claim } : {}),
        fields: [
          { name: "subject", label: "Pick a suggestion, search subjects, or type a new name", type: "subject", particleId: ids[0] },
        ],
        confirmLabel: "Assign",
      });
      if (!out || !out.subject) return KEPT;
      // A 36-character UUID is an explicit subject id; anything else is a name
      // the engine resolves.
      const value = out.subject.trim();
      const isId = isSubjectId(value);
      const written = await client.assignSubject(ids[0], isId ? { subject_id: value } : { subject_name: value });
      const name = (out[SUBJECT_LABEL("subject")] ?? "").trim() || value;
      return { resolved: true, assigned: name, mark: markOf(name, written?.subject_id, written?.event_id) };
    }
    case "accept-subject": {
      if (ids.length === 0) return KEPT;
      const shown = (card.particles ?? []).find((p) => p.particle_id === ids[0])?.suggested_subjects ?? [];
      if (shown.length === 0) return KEPT;
      let written;
      try {
        written = await client.acceptSubject(ids[0], shown);
      } catch (e) {
        const current = suggestionOf(e);
        if (current === null) throw e;
        return {
          resolved: false,
          notice: current.length ? SUGGESTION_MOVED_NOTICE : SUGGESTION_GONE_NOTICE,
          suggested: current,
        };
      }
      // The names as the card showed them; one subject keeps Change subject,
      // several keep Undo alone (there is no one link to change).
      const linked = written.subject_ids ?? [];
      const name = shown.map((s) => s.name).join(", ");
      return {
        resolved: true,
        assigned: name,
        mark: markOf(name, linked.length === 1 ? linked[0] : undefined, written.event_id),
      };
    }
    case "change-subject": {
      const mark = ctx.mark;
      if (ids.length === 0 || !mark?.subjectId) return KEPT;
      const claim = (card.particles ?? []).find((p) => p.particle_id === ids[0])?.content;
      const out = await ctx.ask({
        title: "Change subject",
        message: `Replace ${mark.subject} on this claim. Its confidence and provenance stay as they are; only this subject link changes.`,
        ...(claim ? { about: claim } : {}),
        fields: [
          { name: "subject", label: "Pick a suggestion, search subjects, or type a new name", type: "subject", particleId: ids[0] },
        ],
        confirmLabel: "Change",
      });
      if (!out || !out.subject) return KEPT;
      const value = out.subject.trim();
      const isId = isSubjectId(value);
      // Picking the subject already linked changes nothing: send nothing.
      if (isId && value === mark.subjectId) return KEPT;
      const target = isId ? { to_subject_id: value } : { to_subject_name: value };
      const written = await subjectWrite(() =>
        client.changeSubject(ids[0], { from_subject_id: mark.subjectId!, ...target }),
      );
      if (typeof written === "string") return { resolved: false, notice: written };
      const name = written.added_subject_name ?? ((out[SUBJECT_LABEL("subject")] ?? "").trim() || value);
      const next = markOf(name, written.added_subject_id ?? undefined, written.event_id);
      return { resolved: true, mark: { ...next, changed: true, previous: mark } };
    }
    case "undo-subject": {
      const mark = ctx.mark;
      if (ids.length === 0 || !mark?.eventId) return KEPT;
      const written = await subjectWrite(() => client.undoSubjectChange(ids[0], mark.eventId!));
      if (typeof written === "string") return { resolved: false, notice: written };
      return { resolved: true, mark: mark.previous ?? null };
    }
    case "retract":
      return retract(card, ctx);
    case "restore": {
      // A demotion card holds (retired, replacement). The button rules the
      // replacement wrong: the retired claim returns and the replacement is
      // retracted.
      if (card.kind !== "demotion" || ids.length !== 2) return KEPT;
      const ok = await confirm(ctx, RESTORE_TITLE, RESTORE_MESSAGE, "Restore");
      if (!ok) return KEPT;
      await client.restoreRetirement(ids[0], "wrong");
      return DONE;
    }
    case "reindex": {
      await client.reindex();
      return DONE;
    }
    case "affirm": {
      await client.affirm(ids[0] ?? "", card.key);
      return DONE;
    }
    case "snooze": {
      await client.snoozeCard(card.key, ids);
      return DONE;
    }
    case "accept":
      if (card.kind !== "proposed_abstraction") return KEPT;
      // Asserts the derived belief at once: the card already shows the claim
      // and every specific under it.
      return ruleOnAbstraction(client, { card_key: card.key, gesture: "accept" });
    case "reject": {
      if (card.kind !== "proposed_abstraction") return KEPT;
      const out = await ctx.ask({
        title: REJECT_TITLE,
        message: REJECT_MESSAGE,
        fields: [{ name: "reason", label: "Reason (optional)", type: "text" }],
        confirmLabel: "Reject",
      });
      if (!out) return KEPT;
      const reason = (out.reason || "").trim();
      return ruleOnAbstraction(client, { card_key: card.key, gesture: "reject", ...(reason ? { reason } : {}) });
    }
    case "next-card":
      // Every belief on the card was assigned here: nothing left to send.
      return DONE;
    case "dismiss": {
      if (card.kind === "uncited_url" && card.corpus_url) {
        await client.dismissUrl(card.corpus_url);
        return DONE;
      }
      if (card.kind === "duplicate_group") return ruleOnGroup("dismiss", card, ctx);
      // A stitch card's lasting ruling is its separate.
      if (card.kind === "stranded_region") return ruleOnRegion("separate", card, ctx);
      // A belief card's dismiss is a snooze with no window: permanent. On a
      // source card with suggested beliefs it names only the others.
      if (foldsOthers(card)) {
        const others = otherIds(card);
        if (others.length === 0) return KEPT;
        await client.snoozeCard(card.key, others);
        return { resolved: false, dismissed: others };
      }
      await client.snoozeCard(card.key, ids);
      return DONE;
    }
    default:
      return KEPT;
  }
}

// --- Ruling on a duplicate group -------------------------------

/** What each group gesture asks, and the checkbox list's label. */
const GROUP_FORMS: Record<"merge" | "split", { title: string; message: string; label: string; confirm: string }> = {
  merge: {
    title: "Merge duplicates",
    message:
      "Check the members that state one claim. They are linked to one hub and every belief stays active. " +
      "An answer shows whichever linked member ranks highest, so leave unchecked a member that states less.",
    label: "Same claim",
    confirm: "Merge",
  },
  split: {
    title: "Split off",
    message:
      "Check the beliefs to separate from the others, and leave at least one unchecked. " +
      "The checked and unchecked beliefs are never grouped together again.",
    label: "Separate these",
    confirm: "Split off",
  },
};

/** A group of this many members or fewer is checked whole by default (the engine's `all` limit). */
export const GROUP_ALL_LIMIT = 10;

/** Why a merge with one option checked is not sent. */
export const GROUP_MERGE_NEEDS_TWO = "Check two or more to merge. Beliefs already linked count as one.";

/** Why a split with every option checked is not sent. */
export const GROUP_SPLIT_NEEDS_REST =
  "Leave at least one unchecked: a split separates the checked beliefs from the rest. " +
  "If none of them are the same claim, use Not duplicates.";

/** How an option names a set of beliefs a merge already linked. */
export function linkedSetText(size: number): string {
  return `${size} beliefs already linked`;
}

/**
 * The group form's options: one per linked set and one per other belief, in
 * the card's order. A linked set is merged or split whole, so it
 * is one choice, worded by its first member; listing each member let an
 * operator check only beliefs already linked, which merges nothing.
 */
export function groupOptions(card: CurationCard): ChoiceOption[] {
  const briefs = new Map((card.particles ?? []).map((b) => [b.particle_id, b]));
  const setOf = new Map<string, string[]>();
  for (const set of card.linked_sets ?? []) for (const pid of set) setOf.set(pid, set);
  const seen = new Set<string>();
  const options: ChoiceOption[] = [];
  for (const pid of card.particle_ids ?? []) {
    if (seen.has(pid)) continue;
    const set = setOf.get(pid) ?? [pid];
    for (const member of set) seen.add(member);
    const shown = set.find((m) => briefs.has(m));
    if (shown === undefined) continue;
    const tags = [shown.slice(0, 8)];
    if (card.survivor_id && set.includes(card.survivor_id)) tags.push("survivor");
    if (set.length > 1) tags.push(linkedSetText(set.length));
    options.push({
      value: shown,
      label: truncate(briefs.get(shown)?.content ?? "", 140),
      detail: tags.join(" · "),
    });
  }
  return options;
}

async function ruleOnGroup(
  gesture: "merge" | "split" | "dismiss",
  card: CurationCard,
  ctx: ActionContext,
): Promise<ActionResult> {
  const key = card.key ?? "";
  if (gesture === "dismiss") {
    const n = (card.particle_ids ?? []).length;
    const ok = await confirm(
      ctx,
      "Not duplicates",
      `None of these ${n} beliefs are the same claim? They are never grouped with each other again.`,
      "Not duplicates",
    );
    if (!ok) return KEPT;
    await ctx.client.duplicateGroup({ card_key: key, gesture, members: [] });
    return DONE;
  }
  // Every member must be on the form: a larger group's slice briefs only some.
  let full = card;
  if ((card.particles ?? []).length < (card.particle_ids ?? []).length) {
    full = await ctx.client.curationCard(key);
  }
  const options = groupOptions(full);
  const form = GROUP_FORMS[gesture];
  const all = gesture === "merge" && (full.particle_ids ?? []).length <= GROUP_ALL_LIMIT;
  const out = await ctx.ask({
    title: form.title,
    message: form.message,
    fields: [
      {
        name: "members",
        label: form.label,
        type: "choices",
        options,
        ...(all ? { value: options.map((o) => o.value).join(",") } : {}),
      },
    ],
    confirmLabel: form.confirm,
  });
  const members = (out?.members ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  if (!out || members.length === 0) return KEPT;
  // One option is one linked set or one belief, so a merge needs two.
  if (gesture === "merge" && members.length < 2) return { resolved: false, notice: GROUP_MERGE_NEEDS_TWO };
  // A split names one side; the engine refuses one that names every member.
  // Count the card's nodes (each linked set once), not the options drawn: an
  // option is skipped for a member with no brief.
  if (gesture === "split" && members.length >= groupClaimCount(full)) {
    return { resolved: false, notice: GROUP_SPLIT_NEEDS_REST };
  }
  await ctx.client.duplicateGroup({ card_key: key, gesture, members });
  // A merge of some members, or a split, leaves a smaller group in the queue.
  return { resolved: true };
}

// --- Ruling on a stranded region --------------------------------

/** What each stitch gesture asks, and which candidates it lists. */
const REGION_FORMS: Record<"merge-subjects" | "link-subject", { title: string; message: string; label: string; confirm: string; kind: "identity" | "mention" }> = {
  "merge-subjects": {
    title: "Merge subjects",
    message:
      "Pick the pair that is one entity. The stranded subject is merged into the other: its beliefs and names move to it. The merge can be undone.",
    label: "Same entity",
    confirm: "Merge",
    kind: "identity",
  },
  "link-subject": {
    title: "Link subject",
    message:
      "Pick the belief that is about the subject it names. The subject is added to the belief's subjects; the others stay. The link can be undone.",
    label: "Link",
    confirm: "Link",
    kind: "mention",
  },
};

/** What a client says when the card offers no candidate of the kind asked for. */
export const REGION_NO_CANDIDATE = "This card offers nothing of that kind to act on.";

/** The candidates of one kind on a stitch card, as options of a choice field. */
export function regionOptions(card: CurationCard, kind: "identity" | "mention"): ChoiceOption[] {
  const out: ChoiceOption[] = [];
  for (const c of card.region?.candidates ?? []) {
    if (c.kind !== kind) continue;
    const label =
      kind === "identity"
        ? `${c.source_name ?? c.source ?? ""} → ${c.target_name}`
        : `${truncate(regionBeliefText(card, c.belief ?? ""), 120)} → ${c.target_name}`;
    out.push({ value: c.id, label, ...(c.matched ? { detail: `names it as “${c.matched}”` } : {}) });
  }
  return out;
}

function regionBeliefText(card: CurationCard, id: string): string {
  const brief = (card.particles ?? []).find((b) => b.particle_id === id);
  return brief?.content ?? id.slice(0, 8);
}

async function ruleOnRegion(
  gesture: "merge-subjects" | "link-subject" | "separate",
  card: CurationCard,
  ctx: ActionContext,
): Promise<ActionResult> {
  const key = card.key ?? "";
  if (gesture === "separate") {
    const n = (card.region?.subjects ?? []).length;
    const ok = await confirm(
      ctx,
      "Separate",
      `These ${n} subjects are about something the rest of the store does not hold? The card returns only when a new subject joins them.`,
      "Separate",
    );
    if (!ok) return KEPT;
    await ctx.client.strandedRegion({ card_key: key, gesture });
    return DONE;
  }
  const form = REGION_FORMS[gesture];
  const options = regionOptions(card, form.kind);
  if (options.length === 0) return { resolved: false, notice: REGION_NO_CANDIDATE };
  const out = await ctx.ask({
    title: form.title,
    message: form.message,
    fields: [{ name: "candidate", label: form.label, type: "choice", options, value: options[0].value, required: true }],
    confirmLabel: form.confirm,
  });
  const candidate = (out?.candidate ?? "").trim();
  if (!out || !candidate) return KEPT;
  await ctx.client.strandedRegion({ card_key: key, gesture, candidate });
  // The other candidates may still be open: the card leaves the backlog once none is.
  return DONE;
}

// --- Ruling on beliefs nobody has examined ---------------------

/** The most members one retire covers (the engine's `curation.unexamined.retire_page` default). */
export const UNEXAMINED_RETIRE_PAGE = 25;

/** The members a form lists: only those briefed, since a ruling covers only what was shown. */
export function unexaminedOptions(card: CurationCard): ChoiceOption[] {
  return (card.particles ?? []).map((b) => {
    const tags = [b.particle_id.slice(0, 8)];
    if (typeof b.exposure_sessions === "number") tags.push(`shown to ${b.exposure_sessions} sessions`);
    return { value: b.particle_id, label: truncate(b.content ?? "", 140), detail: tags.join(" · ") };
  });
}

/** The preview a retire asks to confirm: each member with what the retirement rests on. */
export function retirePreviewText(lines: UnexaminedRetireLine[]): string {
  const rows = lines.map((l) => `• ${truncate(l.content, 120)}\n  ${l.grounds}`);
  return `Retract ${lines.length} belief(s)? Each becomes RETRACTED and stays in the store; a restore returns one.\n\n${rows.join("\n")}`;
}

const UNEXAMINED_FORMS: Record<"affirm" | "retire", { title: string; message: string; label: string; confirm: string }> = {
  affirm: {
    title: "Read and right",
    message: "Check the beliefs you have read and found right. Only those are recorded; the rest stay on the card.",
    label: "Read, and right",
    confirm: "Affirm",
  },
  retire: {
    title: "Retract unexamined beliefs",
    message:
      "Check the beliefs you have read and found not worth keeping. Their only grounds are that sessions were shown them and none acted on them, which a true background fact also meets.",
    label: "Not worth keeping",
    confirm: "Preview",
  },
};

async function ruleOnUnexamined(
  gesture: "affirm" | "retire",
  card: CurationCard,
  ctx: ActionContext,
): Promise<ActionResult> {
  const key = card.key ?? "";
  const form = UNEXAMINED_FORMS[gesture];
  const options = unexaminedOptions(card).slice(0, gesture === "retire" ? UNEXAMINED_RETIRE_PAGE : undefined);
  if (options.length === 0) return KEPT;
  const out = await ctx.ask({
    title: form.title,
    message: form.message,
    fields: [
      { name: "members", label: form.label, type: "choices", options, required: true },
      ...(gesture === "retire" ? [{ name: "reason", label: "Reason", type: "text" as const, value: RETIRE_DEFAULT_REASON, required: true }] : []),
    ],
    confirmLabel: form.confirm,
  });
  const members = (out?.members ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  if (!out || members.length === 0) return KEPT;
  if (gesture === "affirm") {
    await ctx.client.unexamined({ card_key: key, gesture, members });
    return afterMembers(card, members, ctx);
  }
  const reason = (out.reason ?? "").trim();
  if (!reason) return { resolved: false, notice: RETIRE_NEEDS_REASON };
  const preview = await ctx.client.unexamined({ card_key: key, gesture: "preview", members });
  const ok = await confirm(ctx, "Retract these beliefs", retirePreviewText(preview.preview ?? []), "Retract");
  if (!ok) return KEPT;
  await ctx.client.unexamined({ card_key: key, gesture, members, reason });
  return afterMembers(card, members, ctx);
}

/**
 * How a ruling on some of an unexamined card's members ends.
 * The ruled members leave the card and the rest stay, so the card stays
 * open: it is read again and drawn in place, briefed with as many members as
 * before. Only a ruling on its last member resolves it. A failed read keeps
 * the card without the ruled members, since the write itself succeeded.
 */
async function afterMembers(card: CurationCard, ruled: readonly string[], ctx: ActionContext): Promise<ActionResult> {
  const gone = new Set(ruled);
  if ((card.particle_ids ?? []).every((id) => gone.has(id))) return DONE;
  const shown = Math.max((card.particles ?? []).length, 1);
  let fresh: CurationCard;
  try {
    fresh = await ctx.client.curationCard(card.key ?? "");
  } catch (e) {
    // 404: no live card has the key, so its last members went elsewhere.
    // Any other failure keeps the card without the ruled members: the write landed.
    if (e instanceof ApiError && e.status === 404) return DONE;
    fresh = {
      ...card,
      particle_ids: (card.particle_ids ?? []).filter((id) => !gone.has(id)),
      particles: (card.particles ?? []).filter((p) => !gone.has(p.particle_id)),
    };
  }
  if ((fresh.particle_ids ?? []).length === 0) return DONE;
  return { resolved: false, card: { ...fresh, particles: (fresh.particles ?? []).slice(0, shown) } };
}

/** The reason the retire form starts with, as the retract forms start with theirs; the owner may replace it. */
export const RETIRE_DEFAULT_REASON = "not worth keeping";

/** Why a retire with no reason is not sent. */
export const RETIRE_NEEDS_REASON = "Give a reason to retract them. It is recorded with the retraction.";

async function pickUnexaminedMember(gesture: string, card: CurationCard, ctx: ActionContext): Promise<string | null> {
  const options = unexaminedOptions(card);
  if (options.length === 0) return null;
  const out = await ctx.ask({
    title: gesture === "supersede" ? "Edit one belief" : "Retract one belief",
    message: "Pick the belief to rule on. The others stay on the card.",
    fields: [{ name: "member", label: "Belief", type: "choice", options }],
    confirmLabel: "Next",
  });
  return out?.member || null;
}

async function retract(card: CurationCard, ctx: ActionContext): Promise<ActionResult> {
  const ids = card.particle_ids ?? [];
  if (card.kind === "retracted_restatement" && ids.length === 2) {
    // The card holds (belief, retracted claim): the belief is retracted, with
    // the claim it restates as the reason the operator may edit first.
    const out = await ctx.ask({
      title: "Retract belief",
      message: "Retract this belief as a copy of the claim you retracted (ACTIVE → RETRACTED).",
      fields: [{ name: "reason", label: "Reason", type: "text", value: `restates ${ids[1]}` }],
      confirmLabel: "Retract",
    });
    if (!out) return KEPT;
    await ctx.client.operatorRetract(ids[0], out.reason || `restates ${ids[1]}`);
    return DONE;
  }
  // A contradiction card holds (this claim, contradicting claim): the
  // gesture rules on this claim alone, like a single-belief card.
  if (ids.length === 1 || (card.kind === "contradiction" && ids.length > 0)) {
    const out = await ctx.ask({
      title: "Retract belief",
      message: "Retract this single belief (ACTIVE → RETRACTED).",
      fields: [{ name: "reason", label: "Reason", type: "text", value: "curation retract" }],
      confirmLabel: "Retract",
    });
    if (!out) return KEPT;
    await ctx.client.operatorRetract(ids[0], out.reason || "curation retract");
    return DONE;
  }
  // No single belief: retract the whole source, which the card does not name,
  // so the operator gives its entry id; then show the blast radius first.
  const entry = await ctx.ask({
    title: "Source entry id",
    message:
      "Whole-source retract operates per corpus entry. Enter the entry id of the source to retract.",
    fields: [{ name: "entry_id", label: "Corpus entry id", type: "text" }],
    confirmLabel: "Continue",
  });
  if (!entry || !entry.entry_id) {
    return {
      resolved: false,
      notice: "Whole-source retract needs the source entry id; supersede (edit) the belief instead.",
    };
  }
  const plan = await ctx.client.retractCorpusEntry(entry.entry_id, "curation retract", true);
  const n = plan.retracted_ids?.length ?? 0;
  const ok = await confirm(
    ctx,
    "Retract whole source",
    `This retracts all ${n} live belief(s) from this source. This cannot be undone here.`,
    "Retract all",
  );
  if (!ok) return KEPT;
  await ctx.client.retractCorpusEntry(entry.entry_id, "curation retract", false);
  return DONE;
}

// --- Resolving a conflict --------------------------------------

/** The resolve form's choices, in menu order; filtered per card. */
export const RESOLVE_OPTIONS: ChoiceOption[] = [
  { value: "PREFER_A", label: "Keep A", detail: "A is right. B is demoted, and A's source may gain trust over B's." },
  { value: "PREFER_B", label: "Keep B", detail: "B is right. A is demoted, and B's source may gain trust over A's." },
  { value: "BOTH_VALID", label: "Both valid", detail: "They do not really conflict. Both stay, and the conflict closes." },
  { value: "DISCARD", label: "Discard both", detail: "Neither is worth keeping. Both are retracted." },
  { value: "DEFER", label: "Decide later", detail: "Record a note and leave the conflict open." },
];

const ALL_RESOLVE_ACTIONS = ["PREFER_A", "PREFER_B", "BOTH_VALID", "DISCARD", "DEFER"];

/**
 * The resolve form's choices for a record that holds a restated retired claim.
 * Claim A is the retired claim and B its restatement, so the
 * choices rule on the earlier retirement instead of picking a side, and no
 * source gains trust either way.
 */
export function retiredValueOptions(ruling: string): ChoiceOption[] {
  const stands = `${ruling.charAt(0).toUpperCase()}${ruling.slice(1)} stands`;
  return [
    { value: "PREFER_A", label: `Keep ${ruling}`, detail: "The restatement is set aside and stays out of memory." },
    { value: "PREFER_B", label: "Restore the claim", detail: "The restatement becomes an active belief." },
    {
      value: "BOTH_VALID",
      label: "Both valid",
      detail: "The restatement becomes an active belief, as one of several valid readings. The retired claim stays retired.",
    },
    { value: "DISCARD", label: "Retract the restatement", detail: `${stands}, and the restatement is retracted.` },
    RESOLVE_OPTIONS[4],
  ];
}

async function resolveConflict(card: CurationCard, ctx: ActionContext): Promise<ActionResult> {
  const conflict = card.conflict;
  // The review route takes the record's id, never a member belief's.
  const inconsistencyId = card.inconsistency_id ?? conflict?.inconsistency_id;
  if (!inconsistencyId) {
    return {
      resolved: false,
      notice: "This card names no INCONSISTENCY to resolve; snooze or affirm it instead.",
    };
  }
  if (!ctx.reviewerId) {
    throw new ApiError("not-configured", "Set a reviewer id in settings before resolving.");
  }
  const quote = (b: ParticleBrief | null | undefined): string =>
    b ? `“${truncate(b.content ?? "", 90)}”` : "(no longer in the store)";
  // Offer exactly the engine's `resolve_actions`: it withholds "Keep A" when A
  // is no longer active, for instance. An older engine sends none.
  const offered = card.resolve_actions ?? ALL_RESOLVE_ACTIONS;
  const retired = Boolean(card.retired_value);
  const all = retired ? retiredValueOptions(retiredRuling(card.retired_value?.retirement)) : resolveOptions(conflict);
  const options = all.filter((o) => offered.includes(o.value));
  const withheld = all.filter((o) => o.value !== "DEFER" && !offered.includes(o.value));
  const note = withheld.map((o) => `\n\n${withheldNote(o, conflict)}`).join("");
  const later = card.resolve_actions ? "\n\nTo decide later, cancel and snooze the card." : "";
  const message = (note + later).trim();
  const out = await ctx.ask({
    title: retired ? "Rule on the restatement" : "Resolve the conflict",
    // The claims are the card's own: a client that draws the form under the
    // card leaves them out, and one whose form covers the card shows them.
    about: `${retired ? "Retired" : "A"}: ${quote(conflict?.a)}\n` + `${retired ? "Restated" : "B"}: ${quote(conflict?.b)}`,
    ...(message ? { message } : {}),
    fields: [
      { name: "action", label: "Resolution", type: "choice", options },
      { name: "note", label: "Note (optional)", type: "textarea" },
    ],
    confirmLabel: "Resolve",
  });
  if (!out || !out.action) return KEPT;
  await ctx.client.review(inconsistencyId, out.action as ResolutionAction, ctx.reviewerId, out.note || undefined);
  return DONE;
}

type SideFate = "active" | "restored" | "inactive";

/** What keeping a claim does to it: an ACTIVE claim stays, a quarantined one
 * becomes ACTIVE, any other inactive claim stays as it is. */
function fateOf(b: ParticleBrief | null | undefined): SideFate {
  if (!b || b.status === "ACTIVE") return "active";
  return isQuarantined(b.status, b.status_reason) ? "restored" : "inactive";
}

/** The options with "Keep B" and "Both valid" worded for this record's claims. */
export function resolveOptions(conflict: ConflictBrief | null | undefined): ChoiceOption[] {
  const a = fateOf(conflict?.a);
  const b = fateOf(conflict?.b);
  const fate = (side: string, f: SideFate): string =>
    f === "active" ? `${side} stays active.` : f === "restored" ? `${side} becomes an active belief.` : `${side} stays inactive.`;
  return RESOLVE_OPTIONS.map((o) => {
    if (o.value === "PREFER_B" && (a !== "active" || b === "restored")) {
      const kept = b === "restored" ? "B is right and becomes an active belief." : "B is right.";
      const lost = a === "active" ? "A is demoted" : "A stays inactive";
      return { ...o, detail: `${kept} ${lost}, and B's source may gain trust over A's.` };
    }
    if (o.value === "BOTH_VALID" && (a !== "active" || b !== "active")) {
      return { ...o, detail: `They do not really conflict, and the conflict closes. ${fate("A", a)} ${fate("B", b)}` };
    }
    return o;
  });
}

function withheldNote(option: ChoiceOption, conflict: ConflictBrief | null | undefined): string {
  const side = option.value === "PREFER_A" ? "A" : "B";
  const brief = side === "A" ? conflict?.a : conflict?.b;
  if (!brief) return `Not offered: ${option.label}. Claim ${side} is no longer in the store.`;
  const why = reasonNote(brief.status_reason);
  return (
    `Not offered: ${option.label}. Claim ${side} is ` +
    `${statusText(brief.status, brief.status_reason)}` +
    (why ? ` (${why})` : "") +
    ", and resolving this conflict cannot make it active again."
  );
}

function truncate(text: string, max: number): string {
  return text.length <= max ? text : `${text.slice(0, max - 1)}…`;
}

// --- Subject search -------------------------------------------------------------

/**
 * Where a `subject` field's answer carries the text it showed: a pick submits
 * the subject's id under the field's name, and its name under this key.
 */
export function SUBJECT_LABEL(name: string): string {
  return `${name}.label`;
}

/** Fewer characters than this search nothing. */
export const SUBJECT_SEARCH_MIN = 2;
/** The most matches a `subject` field lists. */
export const SUBJECT_SEARCH_LIMIT = 8;
/** What a `subject` field says when nothing matches what was typed. */
export const SUBJECT_NO_MATCH = "No subject matches. Assign resolves the name as typed, creating the subject if needed.";

/** One matching subject as a pick: its id, its name, and what tells it apart. */
export function subjectOption(s: Subject & { id: string }): ChoiceOption {
  const aliases = (s.aliases ?? []).filter((a) => a !== s.canonical_name).slice(0, 3);
  const detail = [s.subject_class ?? "", aliases.length ? `also: ${aliases.join(", ")}` : ""]
    .filter(Boolean)
    .join(" · ");
  return detail ? { value: s.id, label: s.canonical_name, detail } : { value: s.id, label: s.canonical_name };
}

/** The subjects a `subject` field lists for `query`; none below the minimum. */
export async function searchSubjects(client: CurationClient, query: string): Promise<ChoiceOption[]> {
  const q = query.trim();
  if (q.length < SUBJECT_SEARCH_MIN) return [];
  const found = await client.searchSubjects(q, SUBJECT_SEARCH_LIMIT);
  return found
    .filter((s): s is Subject & { id: string } => typeof s.id === "string" && s.id !== "")
    .slice(0, SUBJECT_SEARCH_LIMIT)
    .map(subjectOption);
}

// --- Subject suggestions -------------------------------------------

/** The heading over a `subject` field's suggestions. */
export const SUBJECT_SUGGESTED = "Suggested";
/** What a `subject` field says when its suggestions could not be fetched. */
export const SUBJECT_SUGGEST_FAILED = "Suggestions are not available from this engine. Search instead.";

/** Why a subject was suggested: named in the claim, carried by similar beliefs, or both. */
export function suggestionReason(named: boolean, neighbours: number): string {
  const parts: string[] = [];
  if (named) parts.push("named in the claim");
  if (neighbours > 0) parts.push(`on ${neighbours} similar belief${neighbours === 1 ? "" : "s"}`);
  return parts.join(" · ");
}

/**
 * The subjects suggested for a belief, as picks whose detail gives the
 * subject's class and why it was suggested. Throws `ApiError` when the
 * engine does not answer; a client then shows `SUBJECT_SUGGEST_FAILED`.
 */
export async function suggestSubjects(client: CurationClient, particleId: string): Promise<ChoiceOption[]> {
  const found = await client.subjectSuggestions(particleId);
  return found
    .filter((s) => typeof s.subject.id === "string" && s.subject.id !== "")
    .map((s) => {
      const detail = [s.subject.subject_class ?? "", suggestionReason(s.named, s.neighbours)].filter(Boolean).join(" · ");
      const option: ChoiceOption = { value: s.subject.id as string, label: s.subject.canonical_name };
      return detail ? { ...option, detail } : option;
    });
}

/**
 * What a `subject` field lists for the typed `text`: its suggestions, under
 * the heading, while the text is below the search minimum; search matches
 * past it. `matches` is undefined until a search has answered.
 */
export function subjectListing(
  text: string,
  suggestions: ChoiceOption[] | undefined,
  matches: ChoiceOption[] | undefined,
): { heading?: string; options: ChoiceOption[] } | null {
  if (text.trim().length < SUBJECT_SEARCH_MIN) {
    return suggestions && suggestions.length ? { heading: SUBJECT_SUGGESTED, options: suggestions } : null;
  }
  return matches === undefined ? null : { options: matches };
}

/**
 * The store's nearest subjects for one belief, for the buttons under its
 * claim. Never throws: a read the engine refuses or cannot
 * answer gives none, and the row stays as it is.
 */
export async function fetchNearby(client: CurationClient, particleId: string): Promise<SubjectSuggestionItem[]> {
  try {
    const found = await client.subjectSuggestions(particleId, NEARBY_LIMIT);
    return Array.isArray(found) ? found : [];
  } catch {
    return [];
  }
}

// --- Source cards, swipes and failures ----------------------------------------

/** The card one belief of a source card stands for: its own `no_subject` key. */
export function memberCard(card: CurationCard, brief: ParticleBrief): CurationCard {
  return {
    ...card,
    kind: "no_subject",
    key: `no_subject:${brief.particle_id}`,
    particle_ids: [brief.particle_id],
    particles: [brief],
    corpus_entry_id: null,
  };
}

/** A mark from an engine's answer; an engine without the change-subject routes sends no ids. */
function markOf(subject: string, subjectId?: string | null, eventId?: string | null): AssignedMark {
  const mark: AssignedMark = { subject };
  if (subjectId) mark.subjectId = subjectId;
  if (eventId) mark.eventId = eventId;
  return mark;
}

/**
 * Run a subject write; a notice instead of the answer when the engine refuses
 * it on the belief's own state: 409, its links moved since the
 * card was loaded, or 400, the write cannot apply (an Undo already undone
 * elsewhere, say). Either way the card is out of date. Other failures throw.
 */
async function subjectWrite<T>(call: () => Promise<T>): Promise<T | string> {
  try {
    return await call();
  } catch (e) {
    if (e instanceof ApiError && e.status === 409) return SUBJECTS_MOVED_NOTICE;
    if (e instanceof ApiError && e.status === 400) return `${e.message} ${RELOAD_CARD}`;
    throw e;
  }
}

/**
 * The current suggestion a 409 from the accept route carries, or null for any
 * other failure.
 */
function suggestionOf(e: unknown): SuggestedSubject[] | null {
  if (!(e instanceof ApiError) || e.status !== 409) return null;
  const body = e.body as { suggested_subjects?: unknown } | null | undefined;
  const current = body && typeof body === "object" ? body.suggested_subjects : undefined;
  return Array.isArray(current) ? (current as SuggestedSubject[]) : [];
}

/**
 * A card with one belief's suggestion replaced by `suggested`, after the
 * engine refused an accept. A lone card whose belief has none
 * left stops offering the accept.
 */
export function withSuggestion(card: CurationCard, particleId: string, suggested: SuggestedSubject[]): CurationCard {
  const gestures = card.suggested_gestures ?? [];
  return {
    ...card,
    particles: (card.particles ?? []).map((p) =>
      p.particle_id === particleId ? { ...p, suggested_subjects: suggested } : p,
    ),
    suggested_gestures:
      suggested.length === 0 && card.kind === "no_subject" ? gestures.filter((g) => g !== "accept-subject") : gestures,
  };
}

/** True when an action's result changes what its card draws, so the client redraws it. */
export function changesCard(result: ActionResult): boolean {
  return result.resolved || result.suggested !== undefined || result.dismissed !== undefined || result.card !== undefined;
}

/** A source card once its beliefs with no suggestion were dismissed: the suggested ones are left. */
export function withoutOthers(card: CurationCard, dismissed: readonly string[]): CurationCard {
  const gone = new Set(dismissed);
  return {
    ...card,
    particle_ids: (card.particle_ids ?? []).filter((id) => !gone.has(id)),
    particles: (card.particles ?? []).filter((p) => !gone.has(p.particle_id)),
    suggested_gestures: (card.suggested_gestures ?? []).filter((g) => g !== "dismiss"),
    // The engine words it the same way on the next read.
    diagnostic: card.diagnostic.replace(/; [\d,]+ others? with no subject, from /, ", from "),
  };
}

/** A subject id as a pick submits it: the UUID shape, never typed text that happens to be 36 characters. */
export function isSubjectId(value: string): boolean {
  return /^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$/.test(value);
}

/** A source card and the beliefs on it assigned a subject here. */
export interface MemberState {
  card: CurationCard;
  assigned: Record<string, AssignedMark>;
  /** No belief is left on the card: the client moves to the next one. */
  empty: boolean;
}

/**
 * A source card after an action on one of its beliefs ended. An assigned
 * belief stays on the card, marked, and so does one whose subject was changed
 * or undone here; any other resolution removes it. A refused accept redraws
 * the belief with the engine's current suggestion, and removes a belief that
 * has none left.
 */
export function afterMemberAction(
  card: CurationCard,
  particleId: string,
  result: ActionResult,
  assigned: Readonly<Record<string, AssignedMark>>,
): MemberState {
  if (!result.resolved && result.suggested !== undefined && result.suggested.length > 0) {
    return { card: withSuggestion(card, particleId, result.suggested), assigned: { ...assigned }, empty: false };
  }
  if (!result.resolved && result.suggested === undefined) return { card, assigned: { ...assigned }, empty: false };
  if (result.resolved && (result.mark !== undefined || result.assigned !== undefined)) {
    const kept = { ...assigned };
    const mark = result.mark !== undefined ? result.mark : { subject: result.assigned ?? "" };
    // An Undo that left the belief subjectless drops the mark; the belief stays.
    if (mark === null) delete kept[particleId];
    else kept[particleId] = mark;
    return { card, assigned: kept, empty: false };
  }
  const rest = withoutMember(card, particleId);
  const kept = { ...assigned };
  delete kept[particleId];
  // A card drawn by its suggested beliefs holds briefs for those alone. Once
  // the last of them is gone it has no row left to draw, and the engine now
  // lists it only on request: the client moves on.
  const undrawn = (rest.particles ?? []).length === 0 && (card.particles ?? []).length > 0;
  return { card: rest, assigned: kept, empty: (rest.particle_ids ?? []).length === 0 || undrawn };
}

/** The source card once one of its beliefs is resolved; empty means done. */
export function withoutMember(card: CurationCard, particleId: string): CurationCard {
  return {
    ...card,
    particle_ids: (card.particle_ids ?? []).filter((id) => id !== particleId),
    particles: (card.particles ?? []).filter((p) => p.particle_id !== particleId),
  };
}

/**
 * The gesture a swipe stands for: right is the primary gesture, left puts the
 * card away. "advance" skips it locally; null springs it back.
 */
export function swipeGesture(card: CurationCard, direction: "right" | "left", readOnly: boolean): string | null {
  const offered = card.suggested_gestures ?? [];
  const kind = card.kind ?? "";
  // A card drawn by its suggestions is answered row by row: no swipe rules on it.
  if (direction === "right") return readOnly || foldsOthers(card) ? null : primaryGesture(kind, offered);
  if (readOnly) return "advance";
  if (kind === "uncited_url" && card.corpus_url) return "dismiss";
  if (offered.includes("snooze")) return "snooze";
  return "advance";
}

/** How a client reports a failed action. */
export type Failure =
  | { kind: "read-only"; reason: string }
  | { kind: "needs-settings" }
  | { kind: "error"; text: string };

/**
 * A 403 turns the client read-only, with the engine's reason; anything else
 * is shown as an error. (A missing token while loading the queue is the
 * client's settings screen; `queueFailureOf` says so.)
 */
export function failureOf(e: unknown): Failure {
  if (e instanceof ApiError && e.kind === "forbidden") return { kind: "read-only", reason: e.message };
  return { kind: "error", text: e instanceof ApiError ? e.message : `Unexpected error: ${String(e)}` };
}

export function queueFailureOf(e: unknown): Failure {
  if (e instanceof ApiError && e.kind === "not-configured") return { kind: "needs-settings" };
  return { kind: "error", text: e instanceof ApiError ? e.message : `Unexpected error: ${String(e)}` };
}
