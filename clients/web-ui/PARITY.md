# PARITY.md — screen inventory & interaction contract

This document is the **normative spec the future React Native mobile app
mirrors 1:1** — parity by construction, not by retrofit. It
records what the unified web UI does entirely in terms of the
FastAPI contract, so a native client can reproduce every capability without
reverse-engineering this codebase. When the web UI gains or changes a
surface, this file changes **in the same commit**.

## Normative rules (binding on this app and every future client)

1. **Bearer-only auth.** Every call presents the client bearer
   (`Authorization: Bearer …`). **No cookies, no sessions, no web-only auth
   affordance.** The credential is entered by the operator, stored
   client-side only (browser storage here; the platform keystore on
   mobile), never compiled in, never in a URL. Fail-closed: with no token
   configured, the client makes **no call at all**.
2. **No web-only endpoint affordances.** Every capability used here is an
   ordinary endpoint of the contract, callable identically by a
   native client. The engine serves this app same-origin at `/app` purely
   as a convenience; nothing about the API depends on that.
3. **All epistemics render server-computed state** (
   generalized app-wide). Effective confidence, contested badges, as-of
   visibility, ranking — computed by the engine per request, **never** by
   the client. A client draws bars and sets opacities from numbers it was
   given; it performs no confidence math of its own.
4. **Every endpoint a client needs is in the OpenAPI snapshot**
   (`artifacts/openapi.json`). New endpoints added for any UI land there in
   the same change, so generated clients cover them. This app's
   own types are generated from the snapshot (`npm run gen-api`); the
   mobile app should generate its client the same way.
5. **Read-only degrade.** A 403 on a belief write means the store has not
   opted into writes (`mcp.write.enabled_stores` default-deny):
   the client hides write gestures and keeps every read surface
   working. It never retries writes around the gate.
6. **Deep links are API transcriptions.** A shareable location (`#/browse`
   params here; the equivalent screen params on mobile) names exactly the
   API call that renders it — no client-private addressing scheme. Route
   renames never break links: the pre-rename names (`#/queue`, `#/graph`)
   are accepted forever as aliases of `#/curate` / `#/browse`.

## Screen inventory

### 1. Curate (`/app#/curate`) — bus-stop curation

The swipeable, leverage-ranked card feed, served in short batches
(`curation.session_size`, default 7). The header names both the batch and the
backlog it was cut from (`Top N of M cards open, by leverage`, from the
response's `open_count`); a spent batch says how many remain and offers a
refresh. When the response's `reach` block says the rule is applied,
the header counts the awake cards, a second line gives the dormant
count and the window, and a "Dormant cards" checkbox reloads the feed with
`dormant=true`; when the rule is on and did not run, a notice says why. The
wording is `clients/curation-core`'s (`reachView`, `reachText`,
`reachNotAppliedText`), shared with the Claude Code pane. When the response's
`on_request` block counts cards the queue lists only on request (a claim the
engine retired as replaced is already retired, so its card asks for no
decision), one more header line gives the count (`onRequestText`), and the
kind filter's "retired as replaced" entry reloads the feed with
`kind=demotion`. The subjectless kinds have a line of their own
(`subjectlessOnRequestText`; `onRequestLines` gives both): a card of claims
with no subject is in the queue only when the engine has a suggested subject
for one of them, and the line counts the cards left out, which
the kind filter's "subjectless source" and "no subject" entries list. When
the response's `session_bound` counts claims with no subject that no card asks
about because they report only their session's moment, one more
line gives that count (`sessionBoundText`, the third of `onRequestLines`). The
web UI has no listing of them; `particles curate --session-bound` and
`GET /curation?session_bound=true` list them, and each opens by its
`no_subject` key. Each card leads with the engine's `title` and `question`, then the
briefs: claim, subjects, effective confidence, status, asserted date and
source URI. Each brief ends its meta line with a link to that belief's own
page, labelled by the core (`particle 1a2b3c4d →`, `BriefView.linkLabel`) and
addressed `#/browse?particle_id=<id>` (section 3). On a rescoped store each brief also names which projects the belief
is in view for (`observer_scope`), and a duplicate pair whose sides
are in view for different projects carries the engine's `scope_note` saying
what a merge would do to that. Both are server-derived and display only. Status is shown as the raw `status / status_reason` pair,
verbatim, followed by a one-line plain reading of the reason; the Browse
detail panel shows the same pair. The reading is a label table in the client,
not an epistemic computation. The resolve sheet words "Keep B" and "Both
valid" from each claim's state (ACTIVE stays, a quarantined
`PROVENANCE_STALE / CONFLICT_PENDING` claim becomes ACTIVE, any other
inactive claim stays inactive) and names the recorded status of a claim whose
"Keep" is withheld. An open conflict is its own card (kind `inconsistency`, key
`inconsistency:<record id>`): it shows both sides from
`conflict.a` / `conflict.b` (plus a census record's `further_a` /
`further_b`), labelled Claim A / Claim B in `review`'s order, and offers
`resolve` and `snooze`. A contested card that also sits in a conflict shows
the same sides with the card's own belief marked. A "What do these do?"
disclosure lists one line per offered gesture.

**The executable contract**. What this screen shows on each card,
the actions it offers, the forms behind them, the requests they send and every
string come from the shared curation core, `clients/curation-core/`, which
this app renders. Its `fixtures/contract.json` holds, for an example of every
card kind, the card's view and, for each action, the forms, scripted answers,
exact requests and result. Any client checks itself against that file, whether
it renders the core or cannot import it. This section summarises the contract;
where the two differ, the fixtures govern.

| Interaction | API call |
|---|---|
| Load / refresh queue (kind filter, limit, semantic toggle, dormant toggle) | `GET /curation?limit&kind&semantic&dormant` |
| Open one card from a link (`#/curate?card=<key>`) | `GET /curation/cards/{key}` |
| affirm ("still true") | `POST /curation/affirm` |
| snooze / dismiss (belief card) | `POST /curation/snooze` |
| resolve ("Resolve…", on a conflict card: exactly the card's `resolve_actions`, e.g. keep A / keep B / both valid / discard both; decide later is snooze) | `POST /review/{inconsistency_id}`: the card's `inconsistency_id`, never a member belief's id (the route 404s a non-INCONSISTENCY). An engine before 1.162 names this gesture `comment` and sends no `resolve_actions`; the client then offers every action |
| merge duplicate pair | `POST /links` (CO_EVIDENTIAL) or `POST /subjects/{source_id}/merge` |
| deposit cited URL | `POST /corpus/deposit/url`; manual-paste fallback `POST /corpus/deposit/text` |
| dismiss uncited URL | `POST /corpus/links/dismiss` |
| edit (operator supersede) | `POST /particles/{id}/supersede` |
| retract single belief | `POST /particles/{id}/retract` |
| restore a retired claim ("Replacement is wrong", on a "Retired as replaced" card; confirms first) | `POST /particles/{id}/restore` with `replacement: "wrong"`: the card's retired claim, its first id |
| assign subject to orphan | `POST /particles/{id}/subjects` |
| assign a nearby subject (a row's subject button) | `GET /particles/{id}/subject-suggestions?limit=3` when the row is drawn, then `POST /particles/{id}/subjects` with `subject_id` |
| open a source card's beliefs with no suggestion | `GET /curation/cards/{key}` |
| dismiss those beliefs (offered only with them open) | `POST /curation/snooze` with `card_key` and their `particle_ids` |
| link the suggested subject ("Link suggested", on a subjectless belief whose brief carries `suggested_subjects`, each drawn as a "Suggested subject" line) | `POST /particles/{id}/subjects/accept` with `shown`, every suggestion the brief carried. A 409 wrote nothing and carries the current `suggested_subjects`: the client redraws the belief with them, and removes a source card's belief that has none left. The batch relink (`POST /subjects/relink-gated`) is the CLI's; no card offers it, and an older engine's `gated_subjects` card draws with its `relink` named as unsupported |
| accept or reject a proposed generalization ("Accept" writes at once and is never the swipe; "Reject" asks for an optional reason) | `POST /curation/abstraction` with `card_key`, `gesture` (`accept` or `reject`) and, on a reject, an optional `reason`. A 400 wrote nothing: the candidate was already ruled on, or a premise is no longer active |
| whole-source retract (dry-run first, then confirm) | `POST /corpus/{entry_id}/retract` |
| reindex failed snapshots | `POST /reindex` |

**One card by link.** `#/curate?card=<key>` names one card by its key, the
`GET /curation/cards/{key}` call (rule 6). The client looks the card up on its
own, without waiting for the queue, and shows it ahead of the batch until it
is handled; a refresh keeps it there. Once the card is handled the address
returns to `#/curate`. A 404 means no open card has the key: the client says
so and shows the batch. The lookup also answers for an open conflict recorded
since the queue was last built, so the link from a conflict in Browse (section
3) always reaches its card while the conflict is open. The key of a conflict's
card is `inconsistency:<record id>`; the curation core's `conflictCardKey`
composes it.

**Subjectless cards by suggestion**. A `subjectless_source` card
whose beliefs carry a suggestion (`suggested_subjects`, by belief id) is drawn
by those beliefs alone: the engine briefs up to ten of them in a queue answer
and titles the card "Suggested subjects from one source". The beliefs with no
suggestion fold under one line (an `others` block of the card's view, "55
others with no subject"). Opening it reads `GET /curation/cards/{key}` once
when the card held fewer briefs than ids (`needsFullCard`), then draws the
others under the line. `dismiss` is offered only while the line is open and
some belief has no suggestion; it sends `POST /curation/snooze` with exactly
those ids (`otherIds`), the engine names only those whatever a client sends,
and the card stays with the suggested beliefs (`ActionResult.dismissed`,
`withoutOthers`). Closed, the card offers `snooze` alone, a right swipe does
nothing, and it offers "Next card" once every suggested belief is assigned.
A card with no suggested belief draws as before, with `dismiss`.

**Subject buttons on a row**. Every row that takes a subject,
on a source card or a lone `no_subject` card, reads
`GET /particles/{id}/subject-suggestions?limit=3` once when it is drawn
(`nearbyWanted`, `fetchNearby`) and shows each answer as a button labelled
with the route's reason and the subject (`nearbySubjects`: "Named in the
claim", "On 7 similar claims"), never one the row's own suggestion already
names. A press sends `POST /particles/{id}/subjects` with that `subject_id`
and no form; the row is then marked with Change subject and Undo, as after
any assign. A failed read draws no button and leaves the row's actions. The
answers are held by the client for the drawing and are no part of the card.

Interaction contract: cards surface only the engine-computed
`suggested_gestures`; the client invents none. The primary swipe gesture is
the cheapest card-resolving v1 gesture per kind (the preference table is in
the curation core's `src/gestures.ts`). Destructive gestures (retract) confirm, as does
restore, which retracts the replacement; whole-source
retract shows the dry-run blast radius first. A "Retired as replaced" card draws its
two claims as boxes labelled Retired and Replacement, and no diagnostic line:
the engine's diagnostic quotes both claims and the reason, which the boxes
show. Under the boxes it keeps the engine's `demotion.notes` folded behind
"How was it retired?" (a `details` block of the card's view; the pane draws a
toggle). Opened, it lists the lines verbatim (rule 3): both ids, the event
that retired the claim, the rung that decided it and the source dates
compared. Each of the two claim ids in those lines links to that claim's page
(`#/browse?particle_id=<id>`); the pane, whose text lines hold no link, lists
one link per claim under them. Unknown gestures from a newer
engine render disabled, never guessed.

### 2. Query (`/app#/query?q=…`) — ask the store

| Interaction | API call |
|---|---|
| Ask a question | `POST /query` (body `{question}`) |
| Open a link that carries a question (`?q=…`) | none until the operator presses Ask |

**A link never asks.** Any site or application can open a deep link, and this
client holds the key. A question in the address is filled in and waits for
Ask; `scope=query` and `scope=projection` in Browse, which re-run retrieval,
wait for a press in the same way. A press inside the app that leads to such an
address (the scope picker, "open in Browse", the scrubber) runs at once. A
mobile client applies the same rule to a deep link from another app.

Non-streaming v1: one call per question; the client shows **staged local
progress** (the stages pace expectation only — they do not report engine
state; streaming is deferred). Renders: the NL `answer`; per-hit rows with
`status`, stored `confidence.value` vs `effective_confidences[i]`, the
`contested[i]` badge (bases shown, never blended);
`truncation_warning`, `as_of` echo, and `subject_coverage_gaps` as notices.

Cross-links (the unification's payoff — mobile must mirror both):
- **Inline retrieval-set graph** — a collapsed "show the knowledge
  consulted" section under the answer. Expanding fires
  `GET /graph?scope=query&q=<question>` (lazily — never as a hidden tax on
  every query, since query scope re-runs retrieval engine-side) and mounts
  the same graph render as the Browse screen, without the as-of scrubber.
  Under an `answer_refused` response the section inherits the refusal
  framing ("nearest beliefs — likely unrelated"): the graph is
  transparency about retrieval, never visual support for a refused answer.
- **Subject chip** on a hit → browse screen with
  `scope=subject&subject_id=…`.

### 3. Browse (`/app#/browse?…`) — scoped epistemic subgraph

| Interaction | API call |
|---|---|
| Render a scope | `GET /graph?scope=subject\|query\|inconsistency\|projection` + its selector (`subject_id` / `q` / `inconsistency_id` / `manifest`+`section`) `&hops&history&as_of&max_nodes&store` |
| As-of scrubber (per instant) | `GET /graph` re-issued with `as_of=<ISO date>` |
| Open one particle's page (`#/browse?particle_id=<id>`) | `GET /particles/{id}`, then, each on its own, `GET /subjects/{id}` per subject, `GET /particles/{id}/source`, `GET /events?particle=<id>&limit=20` and, for a claim that is not itself a conflict record, `POST /particles/contested-badges` with that one id |
| A one-hop subject scope with no view chosen | `GET /graph?scope=subject&subject_id=…&view=auto`: the overview when the node cap would cut the neighbourhood, the subject render otherwise |
| The Groups / Subjects control | the same call with `view=groups` or `view=subjects` |
| Open a part of an overview | `GET /graph?scope=subject&subject_id=…&part=<groups[].part>&part_kind=<groups[].kind>&members=all&view=auto`. The engine answers with the part's subjects, or with the part's own groups (`view: "groups"`, `enclosing` set) when the part is crowded |
| The Groups / Subjects control on a group part | the same call with `view=groups` or `view=subjects`. It is offered on a group whose `cross_group_links` is above zero |
| Open a group inside a part | `GET /graph?…&part=<groups[].part of the part's overview>&part_kind=<its kind>&depth=2&members=all` |

Screen params mirror the wire params one-to-one. The engine enforces the
anti-hairball invariant with 422 (a whole-store render does not exist —
clients must not try to assemble one).

**One particle by id.** `#/browse?particle_id=<id>`, with no `scope`, names
one particle by its full id, the `GET /particles/{id}` call (rule 6). It is a
page and not a graph render: a retired claim is in no current render, and a
claim with no subject is in no subject's neighbourhood, so no scope can stand
in for it. The page shows the id, the raw `status / status_reason` pair with
its plain reading, the claim, and one line of stored facts: the stored
`confidence.value` (labelled as stored; the route returns no effective
confidence and the client computes none, rule 3), `asserted_at`, `valid_from`,
`valid_until`, `particle_type`, `assertion_modality` and `asserted_by`. An
open INCONSISTENCY record links to its own evidence (`scope=inconsistency`)
and its card (`#/curate?card=inconsistency:<record id>`). For any other claim
the page asks `POST /particles/contested-badges` for that one id, since
`GET /particles/{id}` never fills `contested`: a badge is shown with its
bases and caveat as the engine returned them, with the same two links when it
names a conflict record, and a claim with no badge, or a failed call, shows
nothing. `supersedes` links to that
particle's page. Three more reads fill in as they answer, and a failed one
says so without hiding the rest: each subject by name, linked to
`scope=subject&subject_id=…`; the source's type and address with the passage
folded under how it was found (`match`: the passage the extractor read, a
located paragraph, the whole snapshot, or the engine's `note` when
unavailable); and the operator events that touched the particle, newest first,
each with its type, time, actor, reason, id and a link to every other particle
it names, which for a retirement is the replacement. The page asks for the 20
newest events, and says so when it gets 20, since older ones may exist. A 404
says no particle has the id and offers the scope picker with the id still in
its particle field. Entry points a client must offer:
every brief on a Curate card and both ids of a "Retired as replaced" card's
record (section 1), and the picker, where a full particle id typed into the
query or particle field opens the page (an id is never read as a search). The
subject field is left alone: a subject id has the same form, and it keeps
resolving as a subject. A link that already names a search for an id's
text, `scope=query&q=<particle id>`, still renders that search, with a notice
above it linking to the particle's page.

**A part's own groups.** A link to a part carries `part`,
`part_kind`, `depth` when it is 2, and `view` only when the reader chose one
with the control. A link with no `view` is asked for with `view=auto`, so
the engine, never the client, decides whether a part opens as its groups; a
part near the threshold can therefore open differently on another day, and
the page states the counts the engine read (`enclosing.member_links`,
`enclosing.cross_group_links`). The client draws a part's overview with the
overview's own placement, leaves the anchor out, and draws every entry of
`group_links` as a line whose width is its `particle_count`: a count that
lists no particle. Each line bows towards the middle of the picture, so two
lines among marks on one side stay apart. A part of the subjects in no group,
inside a part, is drawn as a picture and never as the list. The bar above the picture names the anchor, the enclosing
part and, inside it, the opened group; each name returns to that level. A
group inside a part carries its own written title when the engine returns
one (`groups[].title`, written for that level by `particles graph titles`),
drawn as a first-level title is, and the enclosing part's title, when it has
one, is in the bar. The page says "group" where a part's `kind` is `group`
("Open this group", "40 subjects in 7 groups") and "part" for the two other
kinds and for a count that mixes kinds; the parameter stays `part`.

**Inconsistency scope** — a contradiction's evidence: the
INCONSISTENCY record as the anchor plus its disputants with their **true
statuses** (the quarantined loser included), all `retrieval_hit`-flagged.
The client auto-opens the detail panel with the foreground listing
("Conflict evidence", anchor first), and draws the conflict itself on the
canvas: the anchor as a diamond, each disputant as a belief box joined to
it by a "disputes" edge, and each disputant tied by a dotted edge to any of
its subjects the render carries. A pre-subject-binding conflict has zero
subject nodes (engine-disclosed), so these belief nodes are the whole
canvas. Entry points a client must offer: the CONTESTED curation card's
`inconsistency_id` and the contested drill-down text on any particle row
both link `scope=inconsistency&inconsistency_id=…`. The way back is as
required: the open INCONSISTENCY record's row (first in the "Conflict
evidence" panel, and the panel a tap on the diamond opens) links to the
conflict's card, `#/curate?card=inconsistency:<record id>`, and the contested
drill-down on any particle row carries the same link beside "show the
conflict". Seeing a conflict is never more than one step from the card that
settles it. Projection scope
renders a manifest section's deterministic selection the same
way (foreground-flagged); the manifest path resolves engine-side.

A scope-less visit **seeds** the render instead of showing an empty form:
`GET /subjects?order=degree&limit=1` picks the store's most-connected
subject (the ordering is server-computed — the client holds no ranking of
its own), rendered as its 1-hop neighbourhood behind a banner that names
the auto-chosen anchor, with the scope picker kept visible below the
render. An empty store, or a seed-lookup failure (e.g. an older engine
without `order=degree`), degrades to the picker alone. Broken scope params
(e.g. `scope=subject` with no id) also get the picker, not the seed — the
operator was mid-edit.

Render contract (all values arrive in `GraphData`):
- effective confidence → edge opacity / cargo-row bar (decay = fading);
- status → form (ACTIVE solid; SUPERSEDED dashed ghost + supersession
  chain; PROVENANCE_STALE dotted; RETRACTED ☒ tombstone);
- contested → ⚠ badge with the fired bases on the detail panel;
- particles per subject pair → one edge per pair and line kind (current and
  history ghosts apart, retrieval hits apart), its width the number of
  particles on it. In a subject scope that number is the engine's exact
  count (`links[].particle_count`), which includes the particles the
  per-link cap left out of the payload (`links[].truncated`); the panel of a
  capped edge gives the full count and says that anchoring on either subject
  lists the rest. Opacity and
  the ⚠ / ☒ marks are those of its best-supported particle; the client picks
  that particle and never combines confidences. Clicking the edge lists the
  particles;
- subject labels → a fixed size on screen at every zoom, placed by priority
  (the anchor, then contested subjects, then the subjects with the most
  particles) so that none overlap or hang over the edge of the canvas. A
  subject whose label has no room shows it on hover, when opened, or on
  zooming in; a contested one keeps its ⚠ alone where that fits;
- ring order and groups → a subject scope lists its nodes in ring order:
  the anchor, then each hop's groups (`nodes[].cluster`) in number order and
  its ungrouped subjects. Place a hop's subjects in list order, each group
  in one sector with one empty position after it on every track, and put a
  hop on the fewest concentric tracks (at most five) that give each subject
  at least 18 px of arc. A group shows by position only: no colour, size or
  opacity channel encodes it;
- utility evidence → node size only (never opacity);
- node shade → `max_effective_confidence` display aggregate;
- `notices[]` → placed where each applies, never as a banner. A
  `scope` notice is not drawn: the header states what the render shows, and
  names a subject scope's anchor by its label, never by its id. Every
  `limit` with `where: view` and every `note` takes one muted line under the
  header, each in its `short` form, the limits first and the node cut
  (`knob: graph.max_nodes`) before any other; entries that do not fit fold
  into "and N more" from the end, and the first never folds. Selecting the
  line lists every notice but the scope ones in full (`text`). A `limit` with
  `where: panel` is stated in the panel it bounds ("50 of 2,603 claims
  shown" from `nodes[].cargo_truncated`; a line's from `links[].truncated`).
  A `kind` or `where` the client does not know reads as a limit on the view,
  so it shows. A capped render is a disclosed lower bound: never hide a limit
  on the view. `disclosures[]` holds the same sentences unclassified, for a
  client that does not read `notices[]`; `census` is the counts line.
- the overview (`view: "groups"`) → `nodes[]` holds the anchor
  alone and `groups[]` the parts: every neighbour counted in one. Draw each
  part as one mark (area from `member_count`, line to the anchor from
  `particle_count`, shade from `max_effective_confidence`, a band for
  `classes`), captioned by `caption`, with `title.text` above it when the
  part carries a written title: composed text, set apart from
  every label that names a subject. `group_links[]` are counts between two
  parts and open nothing.
- an opened part (`groups[]` holds one entry) → drawn **without the
  anchor**: its subjects and the lines among them, placed as a
  hop's subjects are with no anchor position. The header names the anchor,
  the part and `groups[0].particle_count`, and a subject's panel lists the
  particles it shares with the anchor first. The payload still carries the
  anchor and its links, and the page offers no way to draw them: a first
  build had a control for it, and the owner found the picture it drew no
  help (§ Implementation). The anchor's own subject render
  (`view=subjects`) draws it with its line to each subject it shows.
- the part of `kind: "ungrouped"` → a **list**, not a picture, when no line
  can join two of its subjects: none of `groups[0].members` (asked for with
  `members=all`) has `unread: true`, no notice names the knob
  `graph.max_overview_subjects`, and `links[]` holds no link between two of
  them. One row per member with its label, class and `link_weight`, most
  first. A row opens the particles the payload carries for that subject;
  for one past the node cut it gives the count and anchors on it. A part of
  that kind with an unread member, or with such a link, is drawn like any
  other part: an unread subject's links were not read when the
  neighbourhood was divided, and the opened render carries them.
- detail panel: click any node/edge → the underlying particles (content,
  stored vs effective confidence, status, source link, chain), because
  every visual claim is one click from its substrate.
- history toggle: client-side show/hide of the ghost set from one
  `history=true` response.
- as-of scrubber: slider over [earliest rendered assertion − 1 day … now];
  release re-queries; the "now" end drops `as_of`. Bounds derive from the
  render's own timestamps (presentation), never from epistemic computation.

### 4. Deposit (global sheet)

| Input | API call |
|---|---|
| URL | `POST /corpus/deposit/url` (engine fetch + importer routing + SSRF guard) |
| Pasted text | `POST /corpus/deposit/text` |
| File | `POST /corpus/deposit/file` (multipart) — the mobile share-sheet path is separately deferred |

Exactly one input per deposit; precedence file > URL > text. On mobile,
the platform share sheet should land on these same endpoints (URL/text via
share payloads; files via the multipart endpoint).

### 5. Settings (global)

Engine base URL (optional; empty = same-origin here — a native client
always sets it), the bearer, and the reviewer id recorded on
`POST /review` resolutions. Stored client-side only. A diagnostics footer
shows the client build version and the engine version from `GET /health`.

When a key is saved, a **Copy key** control copies the saved key (never
unsaved typing) to the clipboard, so a device already signed in can hand its
key to another client context without the engine's host. On iOS an installed
(home-screen) web app has storage of its own, apart from the browser tab it
was added from, and the token field is a password field iOS will not copy
from. Opened as an iOS home-screen app with no key saved (and not configured
for a keyless engine), the screen says so above the fields. Saving, and each
start with a key saved, asks the browser to keep this origin's storage
(`navigator.storage.persist()`), so the key is not evicted under storage
pressure. These are client-local and call no endpoint; a native client keeps
the key in the platform keystore and needs neither the notice nor the
persistence request, but may offer the same copy control.

**Appearance** (system / light / dark) is a presentation preference, not
connection config: it applies on change, persists client-side, and gates
nothing. The palette and the epistemic encodings it themes are the
design-system tokens (`design/tokens.css`) — a native client uses the same
token values (light and dark) so a particle looks the same on every surface.

## Error-mapping contract (uniform across screens)

| Engine response | Client behaviour |
|---|---|
| 401 | "engine rejected the token" — direct to settings; never retry-loop |
| 403 (belief write) | flip to read-only degrade (rule 5) |
| 404 | not-found notice with the engine's `detail` |
| 422 | request-shape error; show the engine's `detail` verbatim (e.g. graph scope errors) |
| 429 | rate-limited (`Retry-After`); back off, do not auto-retry writes |
| 503 | dev-key loopback refusal, or a write that waited out the store's writer lock (`storage.write_lock.timeout_seconds`) — surface the `detail`; do not auto-retry writes |
| network failure | "could not reach the engine" with the configured base URL |

## Out of scope (deferred, tracked)

- Streaming query answers — deferred.
- Cursor pagination on browse endpoints — deferred.
- Separate-origin hosting + CORS — deferred.
- Endorse/vouch gesture — deferred. It is the operator's own
  stance toward a belief, and no surface records one yet. The separate
  endorsement primitive was declined.
- HTTP share-sheet deposit (iOS Shortcut → `POST /corpus/deposit/url`) →
  a later milestone.
- The native app itself is deferred — held for a later wrapper; this
  file is the spec it inherits).
