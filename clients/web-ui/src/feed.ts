/*
 * The swipeable, leverage-ranked card feed: the web UI's
 * renderer of the shared curation core.
 *
 * The core decides what each card shows, which actions it offers, the forms
 * and requests behind each, and every string; this module draws its
 * `CardView` as HTML, turns swipes and taps into the core's actions, and
 * shows each form as a sheet. A single-column stack: the top card is
 * interactive. A 403 on any write turns the feed read-only (write actions
 * hidden), with the engine's reason.
 */
import {
  type ActionView,
  type AssignedMark,
  type BriefView,
  type CardView,
  type CurationCard,
  type Form,
  type LinkText,
  type NearbySubject,
  type QueueOptions,
  type SubjectSuggestionItem,
  type ReachView,
  ApiError,
  DEFAULT_READ_ONLY_REASON,
  DORMANT_LABEL,
  HELP_SUMMARY,
  KIND_FILTER,
  LOADING_HINT,
  LOADING_TEXT,
  REFRESH_LABEL,
  SEMANTIC_LABEL,
  SEMANTIC_SKIPPED_TEXT,
  SUBJECT_NO_MATCH,
  cardNotOpenText,
  cardView,
  emptyText,
  errorMessage,
  failureOf,
  kindFilterLabel,
  acceptedNotice,
  afterMemberAction,
  changesCard,
  withSuggestion,
  memberCard,
  backlogOf,
  dormantUnavailable,
  perform,
  queueFailureOf,
  queueHeader,
  onRequestLines,
  fetchNearby,
  nearbyWanted,
  needsFullCard,
  withoutOthers,
  reachNotAppliedText,
  reachText,
  reachView,
  readOnlyText,
  searchSubjects,
  suggestSubjects,
  swipeGesture,
} from "../../curation-core/src/index.ts";
import type { ParticlesApiClient } from "./api";
import { routeHash } from "./router";
import { openSheet } from "./sheet";

/** Pixels a drag moves before the card follows it (lets a selection start first). */
const SWIPE_DEAD_ZONE = 8;
/** A press inside one of these is the element's own, never a swipe. */
const SWIPE_IGNORED = "a, button, input, textarea, select, summary, label, [contenteditable]";

export interface FeedDeps {
  client: ParticlesApiClient;
  reviewerId: string;
  onNeedsSettings: () => void;
  /** The card a link asked for has been handled, or is not open: drop it from the address. */
  onLinkedDone?: () => void;
}

/** How many rows' nearby subjects are read together. */
const NEARBY_TOGETHER = 8;

export class CurationFeed {
  private deps: FeedDeps;
  private root: HTMLElement;
  private cards: CurationCard[] = [];
  /**
   * The backlog `cards` is the head of: every open card, or under the reach
   * rule the awake ones (the dormant ones when listing those).
   */
  private openCount = 0;
  /** How the reach rule divided the open cards; null when it was not applied. */
  private reach: ReachView | null = null;
  /** Why a reach rule that is on did not run, when the engine says. */
  private reachNotice: string | null = null;
  /** The cards the queue lists only on request, in one line, or null with none. */
  private onRequestLine: string | null = null;
  /** The source cards whose beliefs with no suggestion are open, by card key. */
  private others = new Set<string>();
  /** The store's nearest subjects for each belief drawn, by particle id. */
  private nearby: Record<string, SubjectSuggestionItem[]> = {};
  /** The beliefs whose nearby subjects are being read. */
  private nearbyPending = new Set<string>();
  /** Per card key: the element the card is drawn in now. */
  private cardEls = new Map<string, HTMLElement>();
  private options: QueueOptions = {};
  private readOnly = false;
  /** Per card key: the beliefs assigned a subject here, kept on the card, marked. */
  private assigned = new Map<string, Record<string, AssignedMark>>();
  /** The engine's reason for the 403 that made the feed read-only. */
  private readOnlyReason = DEFAULT_READ_ONLY_REASON;
  private semanticSkipped = false;
  private loaded = false;
  private loading = false;
  /**
   * The card a link asked for (`#/curate?card=<key>`), held at the head of
   * the batch until it is handled. `linking` is the key being fetched.
   */
  private linked: CurationCard | null = null;
  private linking: string | null = null;
  /** What became of the last linked lookup that showed no card. */
  private linkNotice: { cls: "error" | "info"; text: string } | null = null;
  /** Why the last queue load failed, while its error is what the view shows. */
  private loadError: { error: unknown } | null = null;

  constructor(root: HTMLElement, deps: FeedDeps) {
    this.root = root;
    this.deps = deps;
  }

  updateDeps(deps: FeedDeps): void {
    this.deps = deps;
  }

  /**
   * Re-target the feed at a new view container (the shell hands each route
   * render a fresh element). The feed object outlives route switches so a
   * slow queue build is not thrown away by navigating: while away it
   * completes into the detached old container, and re-attaching shows the
   * finished queue from memory.
   *
   * `cardKey` is the card a link asked for (`#/curate?card=<key>`): it is
   * looked up on its own (`GET /curation/cards/{key}`) and shown ahead of the
   * batch, without waiting for a slow queue build.
   */
  attach(root: HTMLElement, cardKey?: string): void {
    this.root = root;
    if (cardKey && this.deps.client.isConfigured()) void this.openCard(cardKey);
    if (this.loading) {
      this.renderLoading();
    } else if (this.loaded) {
      this.render();
    } else {
      void this.refresh();
    }
  }

  /** Fetch the queue and render. Fail-closed: no token ⇒ settings screen. */
  async refresh(): Promise<void> {
    if (!this.deps.client.isConfigured()) {
      this.deps.onNeedsSettings();
      return;
    }
    this.loading = true;
    this.loadError = null;
    this.renderLoading();
    try {
      let resp = await this.deps.client.core.curation(this.options);
      if (dormantUnavailable(resp, this.options.dormant ?? false)) {
        // No card is dormant without the rule, so the toggle goes with it.
        this.options.dormant = undefined;
        resp = await this.deps.client.core.curation(this.options);
      }
      // A linked card not yet handled stays at the head of the new batch.
      const held = this.linked && this.cards[0] === this.linked ? this.linked : null;
      const batch = resp.cards ?? [];
      this.cards = held ? [held, ...batch.filter((c) => c.key !== held.key)] : batch;
      const listingDormant = this.options.dormant ?? false;
      this.openCount = backlogOf(resp, this.cards.length, listingDormant);
      this.reach = reachView(resp, listingDormant);
      this.reachNotice = reachNotAppliedText(resp);
      this.onRequestLine = onRequestLines(resp).join(" ") || null;
      this.semanticSkipped = resp.semantic_skipped ?? false;
      this.loaded = true;
      this.render();
    } catch (e) {
      this.loadError = { error: e };
      this.renderError(e);
    } finally {
      this.loading = false;
    }
  }

  /** Look up the card a link asked for and put it at the head of the batch. */
  private async openCard(key: string): Promise<void> {
    if (this.linking === key) return;
    if (this.linked?.key === key && this.cards[0] === this.linked) return;
    this.linking = key;
    this.linkNotice = null;
    try {
      const card = await this.deps.client.core.curationCard(key);
      this.linked = card;
      this.cards = [card, ...this.cards.filter((c) => c.key !== key)];
      this.openCount = Math.max(this.openCount, this.cards.length);
    } catch (e) {
      if (e instanceof ApiError && e.kind === "not-found") {
        // No such open card: the address stops asking for it.
        this.linkNotice = { cls: "info", text: cardNotOpenText(key) };
        this.deps.onLinkedDone?.();
      } else {
        // The lookup itself failed: the address keeps the key, so a reload
        // or a return to this view asks again.
        this.linkNotice = { cls: "error", text: errorMessage(e) };
      }
    } finally {
      this.linking = null;
    }
    this.redraw();
  }

  /** Draw whichever state the feed is in: building, failed, or loaded. */
  private redraw(): void {
    if (this.loading) {
      this.renderLoading();
    } else if (this.loadError) {
      this.renderError(this.loadError.error);
    } else if (this.loaded) {
      this.render();
    }
  }

  /** The linked card and the notice about it, for the views that are not the loaded queue. */
  private appendLinked(): void {
    if (this.linkNotice) this.root.appendChild(banner(this.linkNotice.cls, this.linkNotice.text));
    if (this.linked && this.cards[0] === this.linked) {
      const stack = document.createElement("div");
      stack.className = "stack";
      stack.appendChild(this.renderCard(this.linked));
      this.root.appendChild(stack);
    }
  }

  // --- Rendering ----------------------------------------------------------

  private renderLoading(): void {
    this.root.innerHTML = "";
    // A linked card is drawn while the queue behind it is still building.
    this.appendLinked();
    const el = document.createElement("div");
    el.className = "empty";
    el.textContent = LOADING_TEXT;
    const note = document.createElement("div");
    note.className = "hint";
    note.textContent = LOADING_HINT;
    el.appendChild(note);
    this.root.appendChild(el);
  }

  private render(): void {
    this.root.innerHTML = "";
    this.root.appendChild(this.renderHeader());
    this.root.appendChild(this.renderControls());
    if (this.readOnly) this.root.appendChild(banner("readonly", readOnlyText(this.readOnlyReason)));
    if (this.semanticSkipped) this.root.appendChild(banner("info", SEMANTIC_SKIPPED_TEXT));
    if (this.reachNotice) this.root.appendChild(banner("info", this.reachNotice));
    if (this.linkNotice) this.root.appendChild(banner(this.linkNotice.cls, this.linkNotice.text));

    if (this.cards.length === 0) {
      const done = document.createElement("div");
      done.className = "empty";
      const big = document.createElement("div");
      big.className = "big";
      big.textContent = "✓";
      const line = document.createElement("div");
      line.textContent = emptyText(this.openCount, this.reach);
      done.append(big, line);
      this.root.appendChild(done);
      return;
    }

    const stack = document.createElement("div");
    stack.className = "stack";
    stack.appendChild(this.renderCard(this.cards[0]));
    this.root.appendChild(stack);
  }

  /** The queue's own line: this batch, and the backlog it was cut from. */
  private renderHeader(): HTMLElement {
    const header = document.createElement("div");
    header.className = "header";
    const count = document.createElement("span");
    count.className = "session-count";
    count.textContent = queueHeader(this.cards.length, this.openCount, this.reach);
    header.append(count);
    const reachLine = reachText(this.reach);
    if (reachLine) {
      const line = document.createElement("span");
      line.className = "reach-line";
      line.textContent = reachLine;
      header.append(line);
    }
    if (this.onRequestLine) {
      const line = document.createElement("span");
      line.className = "reach-line";
      line.textContent = this.onRequestLine;
      header.append(line);
    }
    return header;
  }

  private renderControls(): HTMLElement {
    const controls = document.createElement("div");
    controls.className = "controls";

    const kindSel = document.createElement("select");
    for (const k of KIND_FILTER) {
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = kindFilterLabel(k);
      if (k === (this.options.kind ?? "")) opt.selected = true;
      kindSel.appendChild(opt);
    }
    kindSel.onchange = () => {
      this.options.kind = kindSel.value || undefined;
      void this.refresh();
    };

    const semLabel = document.createElement("label");
    const sem = document.createElement("input");
    sem.type = "checkbox";
    sem.checked = this.options.semantic ?? false;
    sem.onchange = () => {
      this.options.semantic = sem.checked;
      void this.refresh();
    };
    semLabel.append(sem, document.createTextNode(SEMANTIC_LABEL));

    const refresh = document.createElement("button");
    refresh.textContent = REFRESH_LABEL;
    refresh.onclick = () => void this.refresh();

    controls.append(kindSel, semLabel);
    if (this.reach) {
      // The reach rule holds dormant cards back; this lists them instead.
      const dormantLabel = document.createElement("label");
      const dormant = document.createElement("input");
      dormant.type = "checkbox";
      dormant.checked = this.options.dormant ?? false;
      dormant.onchange = () => {
        this.options.dormant = dormant.checked || undefined;
        void this.refresh();
      };
      dormantLabel.append(dormant, document.createTextNode(DORMANT_LABEL));
      controls.append(dormantLabel);
    }
    controls.append(refresh);
    return controls;
  }

  /** The card's view as this feed holds it: marks, the open fold, the subjects read so far. */
  private viewOf(card: CurationCard): CardView {
    const key = card.key ?? "";
    return cardView(card, {
      readOnly: this.readOnly,
      assigned: this.assigned.get(key),
      others: this.others.has(key),
      nearby: this.nearby,
    });
  }

  /**
   * Read the store's nearest subjects for the rows just drawn and draw them
   * as buttons. Each belief is read once, a few at a time, so
   * a card of hundreds of rows does not send hundreds of reads together; a
   * read that fails leaves its row as it is. The card may be drawn again
   * while a read is out, so the answer goes to the element the card has then.
   */
  private async loadNearby(card: CurationCard, view: CardView): Promise<void> {
    const wanted = nearbyWanted(view, this.nearby).filter((id) => !this.nearbyPending.has(id));
    if (wanted.length === 0) return;
    for (const id of wanted) this.nearbyPending.add(id);
    const key = card.key ?? "";
    for (let at = 0; at < wanted.length; at += NEARBY_TOGETHER) {
      const chunk = wanted.slice(at, at + NEARBY_TOGETHER);
      const found = await Promise.all(chunk.map((id) => fetchNearby(this.deps.client.core, id)));
      let any = false;
      for (const [i, id] of chunk.entries()) {
        this.nearby[id] = found[i];
        this.nearbyPending.delete(id);
        any = any || found[i].length > 0;
      }
      const cardEl = this.cardEls.get(key);
      const refs = cardEl?.querySelector(".refs");
      if (any && cardEl && refs) refs.replaceChildren(...this.renderRefs(card, this.viewOf(card), cardEl));
    }
  }

  private renderCard(card: CurationCard): HTMLElement {
    const view = this.viewOf(card);
    const el = document.createElement("div");
    el.className = "card";

    const kind = document.createElement("div");
    kind.className = "kind";
    const dot = document.createElement("span");
    dot.className = "dot";
    kind.append(dot, document.createTextNode(view.title));
    if (view.leverage) {
      const lev = document.createElement("span");
      lev.className = "leverage";
      lev.textContent = view.leverage;
      kind.appendChild(lev);
    }
    el.appendChild(kind);

    if (view.question) {
      const q = document.createElement("div");
      q.className = "question";
      q.textContent = view.question;
      el.appendChild(q);
    }

    // A card whose boxes say everything its diagnostic would draws none.
    if (view.diagnostic) {
      const diag = document.createElement("div");
      diag.className = "diagnostic";
      diag.textContent = view.diagnostic;
      el.appendChild(diag);
    }

    // The conflict behind the card, one tap from its evidence graph.
    if (view.evidence) {
      const evidence = document.createElement("a");
      evidence.className = "subject-link";
      evidence.textContent = view.evidence.label;
      evidence.href = routeHash("browse", {
        scope: "inconsistency",
        inconsistency_id: view.evidence.inconsistencyId,
      });
      const row = document.createElement("div");
      row.className = "diagnostic";
      row.appendChild(evidence);
      el.appendChild(row);
    }

    const refs = document.createElement("div");
    refs.className = "refs";
    refs.append(...this.renderRefs(card, view, el));
    el.appendChild(refs);

    el.appendChild(this.renderActions(card, view, el));
    this.attachSwipe(card, el);
    this.cardEls.set(card.key ?? "", el);
    void this.loadNearby(card, view);
    return el;
  }

  private renderRefs(card: CurationCard, view: CardView, cardEl: HTMLElement): Node[] {
    const nodes: Node[] = [];
    for (const r of view.refs) {
      switch (r.type) {
        case "side": {
          const label = document.createElement("div");
          label.className = "side-label";
          label.textContent = r.label;
          nodes.push(label);
          break;
        }
        case "brief": {
          const item = renderBrief(r.brief);
          if (r.flagged) item.classList.add("flagged");
          if (r.assigned) {
            item.classList.add("assigned");
            const mark = document.createElement("div");
            mark.className = "assigned-note";
            mark.textContent = `✓ ${r.assigned}`;
            item.appendChild(mark);
          }
          if (r.subjects) item.appendChild(this.renderNearby(card, r.brief, r.subjects, cardEl));
          if (r.actions) item.appendChild(this.renderMemberActions(card, r.brief, r.actions, cardEl));
          nodes.push(item);
          break;
        }
        case "others":
          nodes.push(this.renderOthers(card, r.label, r.open, cardEl));
          break;
        case "gone": {
          const gone = document.createElement("div");
          gone.className = "particle-meta";
          gone.textContent = r.text;
          nodes.push(gone);
          break;
        }
        case "ids":
          nodes.push(document.createTextNode(r.text));
          break;
        case "show-all":
          nodes.push(this.renderShowAll(card, r.label, cardEl));
          break;
        case "verdict":
        case "note": {
          const note = document.createElement("div");
          note.className = "verdict";
          note.textContent = r.text;
          nodes.push(note);
          break;
        }
        case "details": {
          // Rarely needed, so folded: one line until the operator opens it.
          const details = document.createElement("details");
          details.className = "card-details";
          const summary = document.createElement("summary");
          summary.textContent = r.summary;
          details.appendChild(summary);
          for (const parts of r.lines) {
            const line = document.createElement("div");
            line.className = "detail-line";
            for (const part of parts) {
              line.appendChild(part.particleId ? particleLink(part.particleId, part.text) : document.createTextNode(part.text));
            }
            details.appendChild(line);
          }
          nodes.push(details);
          break;
        }
        case "break":
          nodes.push(document.createElement("br"));
          break;
        case "url":
          nodes.push(link(r.url));
          break;
      }
    }
    return nodes;
  }

  /**
   * A belief on a source card, with the actions of its own
   * `no_subject` key. An assigned belief stays on the card, marked, with
   * Change subject and Undo to correct it; any other resolution
   * removes it, and the card leaves the stack when none is left.
   */
  private renderMemberActions(
    card: CurationCard,
    brief: BriefView,
    actions: ActionView[],
    cardEl: HTMLElement,
  ): HTMLElement {
    const row = document.createElement("div");
    row.className = "gestures";
    for (const a of actions) {
      const btn = document.createElement("button");
      btn.className = "gesture";
      if (a.danger) btn.classList.add("danger");
      btn.textContent = a.label;
      btn.onclick = () => void this.memberAction(a.gesture, card, brief, cardEl);
      row.appendChild(btn);
    }
    return row;
  }

  /**
   * The store's nearest subjects for one belief, as buttons under its claim.
   * Pressing one assigns that subject, the write the Assign
   * form makes.
   */
  private renderNearby(
    card: CurationCard,
    brief: BriefView,
    subjects: NearbySubject[],
    cardEl: HTMLElement,
  ): HTMLElement {
    const row = document.createElement("div");
    row.className = "gestures nearby-subjects";
    for (const s of subjects) {
      const btn = document.createElement("button");
      btn.className = "gesture nearby-subject";
      btn.textContent = s.label;
      btn.onclick = () =>
        void this.memberAction("assign-subject", card, brief, cardEl, { subjectId: s.subjectId, name: s.name });
      row.appendChild(btn);
    }
    return row;
  }

  /** Run one action on one belief of a card, and draw what it left. */
  private async memberAction(
    gesture: string,
    card: CurationCard,
    brief: BriefView,
    cardEl: HTMLElement,
    pick?: { subjectId: string; name: string },
  ): Promise<void> {
    const b = (card.particles ?? []).find((p) => p.particle_id === brief.particleId);
    if (!b) return;
    if (cardEl.classList.contains("busy")) return;
    if (card.kind !== "subjectless_source") {
      // A card of its own: the button stands for the card's gesture.
      if (pick) await this.dispatch(gesture, card, cardEl, pick);
      return;
    }
    let result;
    const busy = new Busy(cardEl);
    try {
      const mark = this.assigned.get(card.key ?? "")?.[brief.particleId];
      result = await perform(gesture, memberCard(card, b), {
        ...this.context(busy),
        ...(mark ? { mark } : {}),
        ...(pick ? { pick } : {}),
      });
      busy.clear();
      if (result.notice) this.root.prepend(banner("info", result.notice));
      // A refused accept redraws the belief with the current suggestion.
      if (!changesCard(result)) return;
    } catch (e) {
      busy.clear();
      this.root.prepend(banner("error", errorMessage(e)));
      return;
    }
    const key = card.key ?? "";
    const after = afterMemberAction(card, brief.particleId, result, this.assigned.get(key) ?? {});
    card.particle_ids = after.card.particle_ids;
    card.particles = after.card.particles;
    this.assigned.set(key, after.assigned);
    if (after.empty) {
      this.advance(cardEl, true);
    } else {
      cardEl.replaceWith(this.renderCard(card));
    }
  }

  /** Take the whole card from the engine: every belief briefed, and what it offers. */
  private async loadFull(card: CurationCard): Promise<boolean> {
    try {
      const full = await this.deps.client.core.curationCard(card.key ?? "");
      card.particle_ids = full.particle_ids;
      card.particles = full.particles;
      card.suggested_subjects = full.suggested_subjects;
      card.suggested_gestures = full.suggested_gestures;
      return true;
    } catch (e) {
      this.root.prepend(banner("error", errorMessage(e)));
      return false;
    }
  }

  /**
   * The line a source card folds its beliefs with no suggestion under.
   * Opening it loads the whole card when only the suggested
   * beliefs are held, then lists the others and offers Dismiss for them.
   */
  private renderOthers(card: CurationCard, label: string, open: boolean, cardEl: HTMLElement): HTMLElement {
    const btn = document.createElement("button");
    btn.className = "gesture others-fold";
    btn.textContent = label;
    btn.setAttribute("aria-expanded", open ? "true" : "false");
    btn.onclick = async () => {
      if (cardEl.classList.contains("busy")) return;
      const key = card.key ?? "";
      if (open) {
        this.others.delete(key);
      } else {
        if (needsFullCard(card) && !(await this.loadFull(card))) return;
        this.others.add(key);
      }
      cardEl.replaceWith(this.renderCard(card));
    };
    return btn;
  }

  /** "Show all N": load the source card with every belief briefed. */
  private renderShowAll(card: CurationCard, label: string, cardEl: HTMLElement): HTMLElement {
    const btn = document.createElement("button");
    btn.className = "gesture show-all";
    btn.textContent = label;
    btn.onclick = async () => {
      if (!(await this.loadFull(card))) return;
      cardEl.replaceWith(this.renderCard(card));
    };
    return btn;
  }

  private renderActions(card: CurationCard, view: CardView, cardEl: HTMLElement): HTMLElement {
    const wrap = document.createElement("div");
    wrap.className = "gestures";
    for (const a of view.actions) {
      const btn = document.createElement("button");
      btn.className = "gesture";
      if (a.primary) btn.classList.add("primary");
      if (a.danger) btn.classList.add("danger");
      const label = document.createElement("span");
      label.textContent = a.label;
      btn.appendChild(label);
      if (a.hint) btn.title = a.hint;
      if (!a.enabled) {
        // A gesture this client cannot send is shown disabled, with why.
        btn.disabled = true;
        const note = document.createElement("span");
        note.className = "note";
        note.textContent = a.note ?? "";
        btn.appendChild(note);
      } else {
        btn.onclick = () => void this.dispatch(a.gesture, card, cardEl);
      }
      wrap.appendChild(btn);
    }
    const holder = document.createElement("div");
    holder.appendChild(wrap);
    // "What do these do?": a tooltip is invisible on touch, so the meanings
    // are one tap away on every card.
    if (view.help.length) {
      const details = document.createElement("details");
      details.className = "gesture-help";
      const summary = document.createElement("summary");
      summary.textContent = HELP_SUMMARY;
      const dl = document.createElement("dl");
      for (const row of view.help) {
        const dt = document.createElement("dt");
        dt.textContent = row.label;
        const dd = document.createElement("dd");
        dd.textContent = row.hint;
        dl.append(dt, dd);
      }
      details.append(summary, dl);
      holder.appendChild(details);
    }
    return holder;
  }

  // --- Swipe --------------------------------------------------------------

  private attachSwipe(card: CurationCard, el: HTMLElement): void {
    let startX = 0;
    let dx = 0;
    let active = false;
    let moving = false;

    // A drag that selects text is not a swipe: the card stays put, and a
    // selection that crosses the threshold never acts on the card.
    const selecting = (): boolean => (window.getSelection()?.toString() ?? "") !== "";
    const cancel = (): void => {
      active = false;
      moving = false;
      dx = 0;
      el.style.transform = "";
    };

    const onStart = (x: number, target: EventTarget | null): void => {
      // A press on a control is that control's, never the start of a swipe.
      if (target instanceof Element && target.closest(SWIPE_IGNORED)) return;
      startX = x;
      dx = 0;
      active = true;
      moving = false;
    };
    const onMove = (x: number): void => {
      if (!active) return;
      if (selecting()) {
        cancel();
        return;
      }
      dx = x - startX;
      // A small dead zone, so a press that turns into a selection never
      // moves the card before the selection exists.
      if (!moving && Math.abs(dx) < SWIPE_DEAD_ZONE) return;
      moving = true;
      el.style.transform = `translateX(${dx}px) rotate(${dx / 40}deg)`;
    };
    const onEnd = (): void => {
      if (!active) return;
      if (selecting() || !moving) {
        cancel();
        return;
      }
      active = false;
      moving = false;
      const threshold = 96;
      // Right is the card's primary action; left puts the card away.
      const direction = dx > threshold ? "right" : dx < -threshold ? "left" : null;
      const gesture = direction ? swipeGesture(card, direction, this.readOnly) : null;
      if (gesture === "advance") {
        this.advance(el);
        return;
      }
      if (gesture) {
        void this.dispatch(gesture, card, el);
        return;
      }
      el.style.transform = "";
    };

    el.addEventListener("touchstart", (e) => onStart(e.touches[0].clientX, e.target), {
      passive: true,
    });
    el.addEventListener("touchmove", (e) => onMove(e.touches[0].clientX), {
      passive: true,
    });
    el.addEventListener("touchend", onEnd);
    // Pointer (desktop) parity. A touch is the touch handlers' alone, so one
    // finger never drives the card twice.
    el.addEventListener("pointerdown", (e) => {
      if (e.pointerType !== "touch" && e.button === 0) onStart(e.clientX, e.target);
    });
    el.addEventListener("pointermove", (e) => {
      if (e.pointerType === "touch" || e.buttons !== 1) return;
      onMove(e.clientX);
      // Once the card follows the pointer, a release anywhere ends the swipe.
      if (moving && !el.hasPointerCapture(e.pointerId)) el.setPointerCapture(e.pointerId);
    });
    el.addEventListener("pointerup", (e) => {
      if (e.pointerType !== "touch") onEnd();
    });
    el.addEventListener("pointercancel", cancel);
  }

  /**
   * Drop the current card and render the next. `resolved` is true when an
   * action wrote to the engine (the card left the backlog too), false for a
   * local skip in read-only mode (it will be back on the next fetch).
   */
  private advance(el?: HTMLElement, resolved = false): void {
    if (el) el.style.opacity = "0";
    const left = this.cards.shift();
    if (left) this.assigned.delete(left.key ?? "");
    if (left) this.others.delete(left.key ?? "");
    if (left) this.cardEls.delete(left.key ?? "");
    this.linkNotice = null;
    if (left && left === this.linked) {
      this.linked = null;
      this.deps.onLinkedDone?.();
    }
    if (resolved) this.openCount = Math.max(this.openCount - 1, this.cards.length);
    // A linked card can be handled while the queue behind it is still
    // building, or after its load failed.
    if (this.loading || this.loadError) {
      this.redraw();
    } else {
      this.render();
    }
  }

  // --- Actions (the curation core's `perform`) -----------------------------

  /** The core's action context. With `busy`, the card shows no busy state
   * while its form is open, and shows it again once the form is answered. */
  private context(busy?: Busy) {
    return {
      client: this.deps.client.core,
      reviewerId: this.deps.reviewerId,
      ask: async (form: Form) => {
        busy?.clear();
        const out = await openSheet(form, {
          searchSubjects: (q: string) => searchSubjects(this.deps.client.core, q),
          suggestSubjects: (particleId: string) => suggestSubjects(this.deps.client.core, particleId),
          noMatchText: SUBJECT_NO_MATCH,
        });
        if (out) busy?.show();
        return out;
      },
    };
  }

  private async dispatch(
    gesture: string,
    card: CurationCard,
    el: HTMLElement,
    pick?: { subjectId: string; name: string },
  ): Promise<void> {
    // One gesture at a time per card: a second click or swipe while the first
    // is in flight would send the same write twice.
    if (el.classList.contains("busy")) return;
    const busy = new Busy(el);
    try {
      const result = await perform(gesture, card, { ...this.context(busy), ...(pick ? { pick } : {}) });
      busy.clear();
      if (result.notice) this.root.prepend(banner("info", result.notice));
      if (result.dismissed) {
        // The beliefs with no suggestion were ruled on; the suggested ones stay.
        const rest = withoutOthers(card, result.dismissed);
        card.particle_ids = rest.particle_ids;
        card.particles = rest.particles;
        card.suggested_gestures = rest.suggested_gestures;
        card.diagnostic = rest.diagnostic;
        this.others.delete(card.key ?? "");
        el.replaceWith(this.renderCard(card));
      } else if (result.card) {
        // Some of an unexamined card's members were ruled on; the rest stay.
        Object.assign(card, result.card);
        el.replaceWith(this.renderCard(card));
      } else if (result.resolved) {
        // An accept, or a subject button, on a card of its own leaves no row
        // to carry Undo: say how.
        if ((gesture === "accept-subject" || pick) && result.mark) {
          this.root.prepend(banner("info", acceptedNotice((card.particle_ids ?? [])[0] ?? "", result.mark)));
        }
        this.advance(el, true);
      } else if (result.suggested !== undefined && result.suggested.length === 0) {
        // The engine refused an accept and the belief has no suggestion left
        // (linked or retired elsewhere, most often): move on, unresolved.
        this.advance(el, false);
      } else if (result.suggested !== undefined) {
        // Refused: the card stays, with what the engine would link now.
        const next = withSuggestion(card, (card.particle_ids ?? [])[0] ?? "", result.suggested);
        card.particles = next.particles;
        card.suggested_gestures = next.suggested_gestures;
        el.replaceWith(this.renderCard(card));
      } else {
        el.style.transform = "";
      }
    } catch (e) {
      busy.clear();
      const failure = failureOf(e);
      if (failure.kind === "read-only") {
        // Read-only engine, or a key that cannot write: degrade the whole feed
        // and say why, in the engine's words.
        this.readOnly = true;
        this.readOnlyReason = failure.reason;
        this.render();
        return;
      }
      el.style.transform = "";
      this.root.prepend(banner("error", errorMessage(e)));
    }
  }

  private renderError(e: unknown): void {
    this.root.innerHTML = "";
    this.root.appendChild(this.renderHeader());
    if (queueFailureOf(e).kind === "needs-settings") {
      this.deps.onNeedsSettings();
      return;
    }
    this.root.appendChild(banner("error", errorMessage(e)));
    // A linked card was looked up on its own, so a failed queue does not hide it.
    this.appendLinked();
  }
}

/** How long a gesture's request runs before its card says it is still waiting. */
const SLOW_GESTURE_MS = 8000;

const WORKING_TEXT = "Working…";
const STILL_WAITING_TEXT =
  "Still waiting for the engine. It may be busy with a maintenance pass. " +
  "If it cannot make the change, this page says so.";

/**
 * A card's busy state while its gesture's request is in flight. The card's
 * buttons are disabled and a status line says it is working, so a slow write
 * never looks like a click that did nothing. Shown at once on construction.
 */
class Busy {
  private note: HTMLElement | null = null;
  private disabled: HTMLButtonElement[] = [];
  private slow: number | undefined;

  constructor(private readonly el: HTMLElement) {
    this.show();
  }

  show(): void {
    if (this.note) return;
    this.el.classList.add("busy");
    this.el.setAttribute("aria-busy", "true");
    this.disabled = [...this.el.querySelectorAll<HTMLButtonElement>("button")].filter((b) => !b.disabled);
    for (const b of this.disabled) b.disabled = true;
    const note = document.createElement("p");
    note.className = "working";
    note.setAttribute("role", "status");
    note.textContent = WORKING_TEXT;
    this.el.appendChild(note);
    this.note = note;
    this.slow = window.setTimeout(() => {
      note.textContent = STILL_WAITING_TEXT;
    }, SLOW_GESTURE_MS);
  }

  clear(): void {
    if (!this.note) return;
    window.clearTimeout(this.slow);
    this.note.remove();
    this.note = null;
    for (const b of this.disabled) b.disabled = false;
    this.disabled = [];
    this.el.classList.remove("busy");
    this.el.removeAttribute("aria-busy");
  }
}

function banner(cls: "error" | "info" | "readonly", text: string): HTMLElement {
  const el = document.createElement("div");
  el.className = `banner ${cls}`;
  el.textContent = text;
  return el;
}

/** A link only for an http(s) address: a `javascript:` URL in an href would run
 * on this origin, which holds the bearer. Anything else is shown as text. */
function link(url: LinkText): Node {
  // The core marks a link linkable only for http(s); the sink checks again.
  if (!url.linkable || !/^https?:\/\//.test(url.text)) return document.createTextNode(url.text);
  const a = document.createElement("a");
  a.href = url.text;
  a.target = "_blank";
  a.rel = "noopener noreferrer";
  a.textContent = url.text;
  return a;
}

/** A belief's id as a link to its own page in Browse (`GET /particles/{id}`). */
function particleLink(particleId: string, text: string): HTMLElement {
  const a = document.createElement("a");
  a.className = "particle-link";
  a.href = routeHash("browse", { particle_id: particleId });
  a.textContent = text;
  return a;
}

/**
 * One belief: the claim, then the core's meta, reason and source
 * lines. The meta line ends with the link to the belief's own page.
 */
function renderBrief(b: BriefView): HTMLElement {
  const item = document.createElement("div");
  item.className = "particle";
  const claim = document.createElement("div");
  claim.className = "claim";
  claim.textContent = b.claim;
  item.appendChild(claim);
  const meta = document.createElement("div");
  meta.className = "particle-meta";
  if (b.meta) meta.append(document.createTextNode(b.meta), document.createTextNode(" · "));
  meta.appendChild(particleLink(b.particleId, b.linkLabel));
  item.appendChild(meta);
  if (b.reason) {
    const reason = document.createElement("div");
    reason.className = "particle-meta";
    reason.textContent = b.reason;
    item.appendChild(reason);
  }
  if (b.source) {
    const src = document.createElement("div");
    src.className = "particle-meta";
    src.appendChild(document.createTextNode("source: "));
    src.appendChild(link(b.source));
    item.appendChild(src);
  }
  // What the store would link a subjectless belief to.
  for (const text of b.suggested ?? []) {
    const line = document.createElement("div");
    line.className = "particle-meta suggested-subject";
    line.textContent = text;
    item.appendChild(line);
  }
  return item;
}
