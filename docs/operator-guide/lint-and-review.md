# Lint and review

The lint operation is the SDK's hygiene tool. Run it routinely; it
surfaces problems you'd otherwise discover in queries.

!!! warning "Migration: `lint` is read-only by default (0.45.0)"

    As of 0.45.0, `particles lint` no longer applies status transitions
    by default; it reports and leaves the store untouched. The
    "Status transition (with `--fix`)" column below fires **only** when
    you pass `--fix`. Any cron job or monitoring script that relied on
    the old implicit auto-fix must now add `--fix` explicitly to keep
    transitioning STALENESS / RETRACTION_CASCADE / CORPUS_LINK_INTEGRITY
    particles. The same flip applies to `POST /lint` (`fix` now defaults
    to `false`).

## What lint catches

The headline findings (the statuses in the third column are defined in
[User guide → concepts → status](../user-guide/concepts.md#status)):

| Finding | Cause | Status transition (with `--fix`) |
|---|---|---|
| `STALENESS` | A particle's `valid_until` has passed | `PROVENANCE_STALE` (reason `VALIDITY_EXPIRED`); next reindex re-extracts. Applied only when you run `lint --fix` (see the note below the table) |
| `RETRACTION_CASCADE` | A particle's provenance chain includes a `RETRACTED` / `SUPERSEDED` particle | `PROVENANCE_STALE` (reason `RETRACTED_DEPENDENCY`) |
| `CORPUS_LINK_INTEGRITY` | A particle references a snapshot that no longer exists | `PROVENANCE_STALE` (reason `CORPUS_ENTRY_MISSING`) |
| `CONTRADICTION` (with `--semantic`) | Two ACTIVE truth-apt particles semantically contradict (LLM-judged), including claims from **different** sources. Candidate pairs are gated by embedding similarity (`lint.contradiction_candidate_threshold`, default 0.6) so the store-wide check does not pay an O(n²) LLM cost. A flag counts as an error only once a second reading on `llm.verification`, given each claim's passage, note name and date, confirms it. | Report-only; resolve via `particles review`. Lint never creates the `INCONSISTENCY` wrapper itself; the §6.6 extraction-time ladder does. |
| `CONTRADICTION_UNCONFIRMED` (with `--semantic`) | A pair the first pass flagged that the second reading did not confirm, at `WARNING`. `second_reading` says which: `rejected` (the reading said the claims do not contradict, and the detail quotes both readings' reasons) or `unread` (no reading ran: the call failed, the LLM became unavailable, or `network.egress` refuses the verification endpoint). A pair an earlier reading rejected is shown from the probe-verdict ledger without a new call. | Read both claims; if they do disagree, record it with `particles review` or retract one. Never a curation card. |
| `NO_SUBJECT` | An ACTIVE CLAIM particle has zero subjects (§6.7 says it SHOULD have ≥ 1), e.g. an import or extraction that could not resolve any subject. Zero-subject claims land in the store rather than being rejected, but are unreachable by subject-filtered query. The §9 populations that legitimately have none are excluded: DOCUMENT_META claims, non-asserted (DECLINED / HYPOTHETICAL) claims, and claims marked `extraction:subject_scope = SELF`, i.e. journal claims about the author, whose subject the privacy gate withholds. Same predicate as the conformance `subject_ids` floor | Surfaced for manual decision (re-extract, link a subject, or retract) |
| `RECENCY_DECAY` | An ACTIVE particle whose `effective_confidence` is materially discounted by **content age** alone: its source's `recency_factor` has fallen so that `1 - recency_factor ≥ lint.recency_decay_threshold` (default 0.5). Sources with no decay config or no known publication date never fire. | **Report-only WARNING**; never flips status (age decay is a recoverable discount, not a provenance break). Re-fetch / reindex if a fresher source version exists. |
| `RETRACTED_RESTATEMENT` | An ACTIVE truth-apt claim whose embedding is at cosine `lint.retracted_restatement_threshold` (default 0.90) or more from a claim you retracted with `particles particle retract`: a copy of the retracted claim, extracted again from another source or left ACTIVE where the retraction did not reach. The detail quotes the retracted claim, its retraction date and reason, and whether the copy was stated before or after the retraction. Two kinds of near neighbour are withheld: a pair in which each claim names a digit-bearing identifier the other lacks (another PR, another worktree), and a claim that names a particle id, which is about a record. Structural, so it needs no `--semantic` and makes no model call. | **Report-only WARNING** and a `retracted_restatement` curation card; never changes a status. Retract the copy if it is the same claim (the card's Retract does that, naming the claim it restates), or dismiss the card if it is not. |

**An expired claim stays answerable until you retire it.** Expiry is
operator-invoked on purpose: the extractor records `valid_until`,
and only `particles lint --fix` turns a passed boundary into a retirement. The
scheduled consolidation cycle does not run it, and plain `query` and the
session digest do not read `valid_until`, so between the boundary and your
next `lint --fix` the claim is still `ACTIVE` and can be returned. A question
about a period is not affected: the window route (`query --during`, `--on`)
and the as-of lens both evaluate `valid_until` against the instant they are
asked about. Run `lint --fix` on the schedule you want expiry to take effect;
the retirement is dated when it is applied, and it writes no operator event
(see [Auditing](auditing.md#what-gets-logged)).

Beyond these, lint reports coverage and quality diagnostics
(`ORPHAN`, `PHANTOM_SUBJECT`, `LOW_COVERAGE_SUBJECT`,
`CONFIDENCE_DECAY`, `GRANULARITY_VIOLATION_CANDIDATE`,
`PENDING_EXTRACTION`, `SCHEMA_VERSION_MISMATCH`, `SCHEMA_VERSION_OLDER_MINOR`, `SCHEMA_VERSION_NEWER_MINOR`,
`WIKIDATA_LINK_MISMATCH`, `BARE_PROPERTIES_KEY`, …), all surfaced for manual decision; use
`--verbose --category <type>` to inspect one category in full.

`LINEAGE_GAP` (`INFO`, one aggregate finding) counts the claims retired as
replaced (by an update, a merge, a supersede, a re-anchor, a held claim's
return, a document sweep or the source-trust rule) for which no record names
the replacement, grouped by how and in which month they were retired. The
replacement is read from the replacing claim's `supersedes` field or from the
event that retired the claim, the same lookup every view uses to say what
replaced a claim. A reindex names no per-claim replacement, so reindexed claims
are never counted. A count that covers only old months is history written
before that kind of retirement recorded its replacement, and needs no action.
A count that grows means some write path retires claims as replaced without
naming the replacement. There is no `--fix`: a lost replacement cannot be
inferred.

Two `INFO` findings concern the **adjudicability default**, the
`assertion_modality` that decides whether the write path may arbitrate a claim:

- `MODALITY_CLASSIFIER_STALE`: one finding per classifier rule other than
  today's, with how many ACTIVE claims it set. A claim extracted before the
  stamp existed reads `legacy-extraction`. Run `particles modality --dry-run`
  to size the backlog and `particles modality` to reclassify it. Claims from
  the journal extractor are left to re-extraction.
- `MODALITY_GRANT_PENDING`: one finding per ACTIVE claim that `particles
  modality` would have made adjudicable. Regeneration never makes that change
  unattended; the finding names the `particles particle reclassify` command
  that would.
- `MODALITY_LENS_DIVERGENCE`: one finding per ACTIVE claim that an adopted
  lens's `modality_rules` read differently from its stored default. A lens
  never changes what the store arbitrates; the finding names the
  `particles particle reclassify` command that would.

```bash
uv run particles lint                # read-only: structural report, mutates nothing
uv run particles lint --semantic     # adds LLM contradiction check (costs tokens)
uv run particles lint --semantic --no-verify  # every first-pass flag as an error, no second reading
uv run particles lint --fix          # apply auto-fixable status transitions
```

With `--semantic`, lint reads each flag a second time while
`audit.verify_contradictions` is on (the default). Before the readings start it
prints how many it will send and their list price, and after the run one line
says what the two passes did:

```
  second reading: 22 flagged pairs to read on claude-sonnet-5, about US$0.10 (--no-verify skips it)
  contradiction check: the first pass flagged 16 of 2,217 probed pairs; a second reading (claude-sonnet-5) confirmed 4, rejected 11, could not read 1 (a call failed or the LLM is unavailable); 6 more pairs an earlier second reading rejected are shown without a new call
```

Against a remote engine the first line comes with the result, since the client
cannot speak while the engine works. The readings add about one call on the
verification model per flag on a store's first semantic lint; a later run pays
only for pairs whose claims are new or changed, because each reading is kept
in the probe-verdict ledger. `particles lint` exits 0 whatever it finds. A
script that reads `error_count` from `--output-format json` now counts only
confirmed contradictions as errors; `--no-verify` (or `verify: false` on
`POST /lint`) keeps the old counts.

Every lint also prints one line about the retracted-restatement check
when the store holds any claim you retracted:

```
  retracted restatements: 15 flagged against 65 retracted claims at cosine 0.90; withheld 6 (4 crossed identifiers, 2 naming a record; --verbose lists them)
```

`--verbose` lists each withheld pair with its similarity, so a true copy that
a withhold dropped can be seen. The line also says how many retracted claims
could not be compared (no vector, or one under another embedding model) and,
when `lint.max_retraction_anchors` (default 2,000, the most recently
retracted first) binds, how many older ones were left out. The 0.90
threshold was chosen for `all-MiniLM-L6-v2`; measure it again before keeping
it under another embedding model.

## The review workflow

For the whole picture of how a conflict is settled before it reaches review,
see [User guide → when sources disagree](../user-guide/conflicts.md).

An `INCONSISTENCY` particle is created when the §6.6 extraction-time
ladder finds a new candidate conflicting with an existing claim it
cannot out-rank on trust. The losing candidate is persisted alongside
it, **quarantined** (status `PROVENANCE_STALE` with
`status_reason = CONFLICT_PENDING`, invisible to query),
so review can recover it in full rather than from an excerpt.

```bash
uv run particles review                              # list pending conflicts
uv run particles review <particle-id> --action PREFER_A
uv run particles review --bulk BOTH_VALID --dry-run  # preview a bulk action
```

Five resolution actions:

| Action | Effect |
|---|---|
| `PREFER_A` | The existing claim wins. The challenger is demoted (quarantined claims flip their reason to `CONFLICT_RESOLVED` in place); a reviewer-derived `SourceTrustStatement` for the preferred source is written, keyed on the corpus entry of the preferred claim's SOURCE provenance (a claim with no source provenance writes none). |
| `PREFER_B` | The challenger wins. The existing claim is demoted to `PROVENANCE_STALE`; a quarantined challenger is promoted to a **new ACTIVE particle** (fresh ID, provenance preserved), unless the store, searched again under the writer lock, now holds a claim near it, which keeps it held behind a new INCONSISTENCY record. Before taking the lock, the review asks the contradiction probe about the nearest claim, and a claim the probe finds no contradiction with does not hold it; a claim the probe contradicts, a probe that gives no answer, or a nearer claim written after the probe still holds it. The trust statement is written. |
| `BOTH_VALID` | The contradiction is apparent, not real. Both claims stay queryable with `uncertainty_nature = ALEATORY`; a quarantined challenger is recovered as a new ACTIVE particle, with the same search under the writer lock as `PREFER_B`. |
| `DEFER` | Record a reviewer note and re-queue; the only action that leaves the conflict open. |
| `DISCARD` | Neither claim is worth keeping, for example two transient session-state claims from one conversation. Both claims are retracted (`RETRACTED` / `CONFLICT_RESOLVED`, a quarantined challenger included) and no trust statement is written. The retirement is not a verdict on the value, so a later restatement is not held for review; to keep a value out for good, use `particles particle retract` instead. |

**Retired-value records.** Some INCONSISTENCY records are not a
conflict between two live claims but a re-assertion of a claim you (or a
review) already retired: a source still says a value that was retracted or
superseded by judgment, and the pipeline held the new copy for you instead of
re-minting it. Their headline reads *"a candidate re-asserts a claim retired by
judgment"* and Particle A is the retired original. Read the actions as:
`PREFER_A`: the retirement stands; `PREFER_B`: lift it (a fresh ACTIVE
particle is minted from the held copy, with the search under the writer lock
above; the original stays retired);
`DISCARD`: let this copy go without ruling again (the original keeps its
retirement, so the value is still held if restated).

`particles review --bulk DISCARD` retracts both sides of every open conflict,
with no undo. It lists each conflict with both claims and asks before it
writes anything; `--dry-run` prints the list only, and `--yes` skips the
prompt for scripted use. Neither
writes a trust statement or triggers a cascade, because the question was
about a value, not a source. Set `extraction.retired_value_quarantine.enabled:
false` to restore the pre-0264 behaviour (re-assertions re-enter ACTIVE).

Every non-DEFER resolution **retracts the `INCONSISTENCY` wrapper
itself** (reason `CONFLICT_RESOLVED`), so resolved conflicts leave the
queue; `particles review` lists only what is still pending. Each
resolution also writes a REVIEW audit particle and a `REVIEW_RESOLVED`
event.

The `SourceTrustStatement`s accumulated from PREFER rulings feed the
trust cascade and the query-time source-trust factor; see
[Tuning → source trust rank](tuning.md#source-trust-rank).

One §6.6 verdict never reaches review: `SUPERSEDED_BY_EXISTING` (the
candidate duplicates a strictly higher-trust existing claim) drops the
candidate at extraction time. The drop is audited: a
`CONFLICT_CANDIDATE_DROPPED` event records the candidate excerpt, the
verdict, and the winning particle ID
(see [Auditing](auditing.md)).

## Rulings on replaced claims

An update can retire a claim in favour of a later one: a new price, a new
employer. The re-anchor pass can too, when it restates a claim whose basis
changed. The curation queue keeps a `demotion` card for each such
retirement whose replacing claim is on record, with both claims quoted.

These cards are listed only on request. The claim on one is already retired,
and a ruling records whether the retirement was right, so the card asks for
no decision. `particles curate` leaves the kind out of the queue and out of
its open count, and says in one line how many such cards there are. The web
UI and the Claude Code pane show the same line, and their kind filter lists
the cards under "retired as replaced". A card still opens by its key.
`particles curate --precision` reads the stored collection and counts these
cards as before: one nobody has ruled on stays in the report as open and
untouched, so leaving the kind out of the queue cannot improve the report. On
the command line:

```bash
uv run particles curate --kind demotion
uv run particles curate apply affirm <key>    # the replacement was right
uv run particles curate apply dismiss <key>   # both claims hold
uv run particles curate apply restore <key> --replacement wrong   # the retirement was wrong
```

Under the two claims the card lists the retirement's own record: both claim
IDs, the event that retired the claim and the check that decided it, whether
the claim was ever active, and, for an update, the source dates the engine
compared. An update between two sources retires the claim from the
earlier-dated one. Those are
the dates of the two sources as wholes: a long session is dated by its start,
so a claim said late in one session can be dated before a claim said early in
a session that started later. A card whose dates do not match when the claims
were said is the case for `restore`.

Affirm and dismiss change no status: dismissing the card leaves the retired
claim retired. `restore` brings the claim back as
[`particle restore`](#restoring-a-replaced-claim) does, with the same two
rulings and no default, and the web UI offers `--replacement wrong` as
**Replacement is wrong**. Over HTTP it is `POST /particles/{id}/restore`, an
operator write.

What the gesture adds is a **labelled pair**. Each affirm or dismiss appends
one line to `demotion-rulings.jsonl` in `benchmark.runs_dir` (default
`~/.particles/benchmark/runs/`), and the gesture's output says so ("Recorded
as a benchmark fixture."). A line holds both claims' texts and content
hashes, the subject, the demotion reason, the probe answers that produced
the retirement when they were recorded, your ruling (`coexist` for a
dismiss, `replacement` for an affirm), who made it and when. Snooze records
nothing. A later ruling on the same pair is appended, and readers take the
newest. The HTTP gestures do the same: `POST /curation/affirm` and a
permanent `POST /curation/snooze` (no `snooze_days`) return the disclosure in
`benchmark_fixture`.

`particles benchmark rot --arm probe` reads that file and re-asks the update
checks about every pair you ruled on, in a section of its own (see
[Memory rot: real pairs](../benchmarks/rot.md#real-pairs-your-own-demotion-rulings)).

**Privacy.** The file holds claim text from your own store, in plain JSON,
under your home directory. Nothing sends it anywhere: the benchmark reads it
locally, and its probe arm sends each pair's two claims to your configured
`semantic_lint` model, as the update sweep itself does. Recording is on by
default because the file stays local. To stop writing it:

```yaml
benchmark:
  record_demotion_rulings: false
```

A retirement whose replacing claim was never recorded has no card. Document
supersession never records one, so a claim a document's newer version
retired is not shown. Neither is an older claim that arrived after its
successor and was stored already retired.

### Automatic retirements at session start

Every claim an update, a document supersession or the re-anchor pass retired
since your previous session is named at the top of the session-start digest,
one line per source the replacing claims came from:

```
_Retired automatically since your last session: 7, from 2 sources._
- session 4f2a1b9c… (2026-10-31) retired 6, e.g. "The user's home city is Boston." → "The user's home city is Denver." · restore all: particles particle restore --from-entry 9e01c2d4 --replacement wrong|holds
- memory file project_notes.md (2026-10-30) retired 1: "Tasks live in Notion." → "Tasks live in Things." · restore: particles particle restore 1c4124ed --replacement wrong|holds
```

The section appears whether or not the session injects the full digest. A
project session sees only retirements whose claim is in view for its
project. At most `mcp.recall.digest_max_retirements` sources are listed
(default 5), newest first; the header counts every retirement. With no
earlier digest on record, the section looks back
`mcp.recall.digest_retirement_window_days` (default 7).

One corpus entry may win at most
`reconciliation.update_supersession.max_retirements_per_entry` update
retirements in any 24 hours (default 5). Past that, its pairs are held for
review, and the run's `EXTRACT_RUN` or `CONSOLIDATION_RUN` record counts them
as `capped_updates`. A file or page that tries to rewrite many of your
memories at once gets through five a day at most, and all of them appear on
one digest line.

### Restoring a replaced claim

```bash
uv run particles particle restore <id> --replacement wrong
uv run particles particle restore <id> --replacement holds
uv run particles particle restore --from-entry <entry-id> --replacement wrong
```

The retired row is never revived. A successor is minted with the claim's
content, confidence, provenance, subjects and embedding, and a
`RETIREMENT_RESTORED` event records your ruling. `--replacement` is required,
because the two rulings fail in opposite directions:

- **`wrong`**: the replacing claim is retracted under operator authority, so
  a re-extraction of the same text from the same source is held for review
  rather than retiring the restored claim again. A later, different value can
  still replace the restored claim. A replacement ruled wrong by mistake has
  no automatic road back yet: state the value again in a note or a session.
  When the records name more than one replacing claim (the replacing claim's
  `supersedes` field and the retiring event disagree), `wrong` is refused,
  because it cannot tell which claim to retract. Retract the wrong claim by
  id, then restore with `holds`.
- **`holds`**: both claims stay ACTIVE, and the restored claim is never again
  retired by a replacement, on any route (extraction, the update sweep, the
  paraphrase pass, a re-extracted file, the re-anchor pass). A later claim
  that conflicts with it is held for review instead.

`--from-entry` applies one ruling to every claim whose replacement came from
that corpus entry within the digest window: the restore a hostile source
calls for. A claim the re-anchor pass restated because it relied on the
retired one is listed by the command and restored on its own. Each ruling is
also appended to `demotion-rulings.jsonl` (`coexist` for `holds`, `rejected`
for `wrong`). The verb is local and operator-only, with no MCP tool. A remote
engine takes one restore at a time through `POST /particles/{id}/restore`,
which needs an operator key, and the curation card's restore uses it.

## Claims with no subject

A claim attached to no subject is missed by every subject-scoped read. The
curation queue cards such claims by source: a source with two or more of them
is one `subjectless_source` card, and a lone claim is a `no_subject` card.

The queue shows such a card only when the store has something to propose.
A claim whose own text or record names a file, a record, an identifier or a
command carries that name as a suggested subject. A card with at least one
such claim is listed under the title "Suggested subjects from one source",
and it lists the claims that have a suggestion, up to ten in the queue. Each
one is a single confirmation: "Link suggested" attaches the subject and
changes nothing else. The claims with no suggestion are counted in one line
("55 others with no subject"), and the full card lists them:

```bash
uv run particles curate --card <key>
uv run particles curate apply accept-subject no_subject:<claim id>
```

A card with no suggested claim is listed only on request. Nothing is degraded
while such a claim waits, and the store has nothing to propose for it, so the
card asks for a ruling on every claim with no help to offer. `particles
curate` leaves these cards out of the queue and out of its open count, and
says in one line how many there are. The web UI and the Claude Code pane show
the same line, and their kind filter lists the cards under "subjectless
source" and "no subject". A card comes back to the queue by itself when a
later build finds a suggestion for one of its claims, and leaves it once its
last suggested claim is linked or retired, with no rebuild. `particles lint`
and the audit census count subjectless claims as before.

```bash
uv run particles curate --kind subjectless_source
uv run particles curate --kind no_subject
```

Dismiss rules that claims can stand without a subject. On a card with
suggestions it covers only the claims that have none, and the card stays open
for the rest; the web UI and the pane offer it only after the line of others
is opened. Once every claim left on a card has a suggestion, the engine
refuses a dismiss of it. Snooze hides the whole card for a while.

In the web UI and the Claude Code pane, every claim that takes a subject also
shows up to three nearby subjects as buttons, each with its reason ("Named in
the claim", "On 7 similar claims"). A press assigns that subject at once, and
the row then offers Change subject and Undo. These are read when the card is
drawn and are not what puts a card in the queue: only a suggestion recovered
from the claim itself does that.

## Session-bound claims (the episode reading)

Most of a coding agent's memory comes from session transcripts, and many of
those claims report one moment of one session: "PR #447 is open", "the version
was bumped from 1.114.1 to 1.114.2". Each session tends to state such a moment
several times in slightly different words, so they arrive in the curation
queue as near-duplicate and contradiction pairs.

Every claim whose sources are all session transcripts
(`curation.session_source_types`, default `CONVERSATION`) carries an
**episode reading**: `session_bound` or `standing`, with the stamp of the
prompt that wrote it. The extractor writes it for new claims. For claims
already stored, `particles episode` reads them, several claims of one
transcript per model call, each beside its source passage:

1. `particles episode --dry-run` prints the backlog and the reader calls it
   needs, and calls no model. On the author's store (2026-11-08) the default
   scope, the sides of the newest collection's pair cards, was 6,521 claims
   in 866 calls.
2. `particles episode --limit 0` reads the whole backlog. It is a paid run:
   price it from the dry run's call count before starting. It commits as it
   goes, so an interrupted run resumes where it stopped.
3. `particles episode --sheet sheet.jsonl` writes the labelling sheet: for
   each stratum and stamp combination, a sample of the pair cards a reading
   would fold, each with both claims, their passages and an empty `label`.
   Label each line `nothing` (nothing to decide) or `something` (a side worth
   keeping as a standing fact).

Nothing is withheld from the queue yet. Each curation build and consolidation
run counts, in shadow, how many pair cards would fold into one card per
session, and `particles curate` prints the count. An entry the labels admit
goes in `curation.episode.admitted` once its bar is met.
`particles particle show` prints a claim's reading and its stamp.

### Session-bound claims on subjectless cards

A claim such as "All 4434 tests pass" has no subject and is about nothing but
its session's moment, so the card that asks which subject it is about has no
useful answer for it. Each curation build counts those claims in shadow:
among the members of the `no_subject` and `subjectless_source`
cards, how many each reading's stamp says report only their session's moment,
those that carry a suggested subject apart from the rest, and how many have no
stored reading at all. `particles curate` prints the count under the pair-card
line. Until a stamp is admitted for this purpose, no claim leaves a card.

1. `particles episode --scope subjectless --dry-run` prints how many
   subjectless transcript claims have no stored reading, the reader calls
   they need and the list-price estimate, and calls no model.
   `particles episode --scope subjectless --limit 0` reads them. It is a paid
   run. Under this scope only a claim with no reading is read, so a reading
   you have labelled keeps its stamp. The verb reads every subjectless
   claim, including one a dismissed source card no longer lists, so its
   backlog can be larger than the unread members `particles curate` counts.
2. `particles episode --scope subjectless --sheet sheet.csv` writes the
   labelling sheet: for each stamp, a random sample of the subjectless claims
   it reads as session-bound, one claim per row with its passage and an empty
   `label`. `--stamp` writes one stamp's rows only, `--sheet-size` sets the
   sample and `--seed` the draw. A cell that a spreadsheet application would
   read as a formula is written with a leading apostrophe, which
   `particles labels record` removes when it reads the claim.
3. Label the rows of one stamp from the top without skipping. The question is
   "is this claim about nothing but its session's moment?": `yes` for a test
   run, a commit landing or a cost total, `no` for a claim about something
   durable you would want to find under a subject.
4. Record the labels and read the bar:

   ```bash
   particles labels record sheet.csv --question episode \
       --subject "<stamp>" --stratum "<stamp>" \
       --audits session_bound --bar withhold@1
   particles labels standings
   ```

   `withhold@1` admits after 43 correct labels in a row. An admit reading
   changes nothing by itself.
5. List the stamp the bar admits in `curation.episode.subject_admitted` and
   restart the engine:

   ```yaml
   curation:
     episode:
       subject_admitted:
         - "regen.episode@d662cc631bad~anthropic:claude-sonnet-5-5"
   ```

   The next curation build leaves out of both subjectless kinds every claim a
   listed stamp reads as session-bound, unless the claim carries a suggested
   subject. A claim a session has used, or one with a source other than a
   session transcript, stays a member whatever its reading. A card left with
   no members is not built. The claim keeps its status, its confidence and
   its lint finding, and nothing is written to it.

With a stamp listed, `particles curate` prints how many claims are not asked
for a subject, and so do the quality report, the audit census and each
consolidation run. `particles curate --kind no_subject --session-bound` lists
them newest first, each under its own `no_subject:<id>` key, and every
gesture still works on that key:

```bash
particles curate --kind no_subject --session-bound
particles curate apply assign-subject no_subject:<id> --subject "<subject>"
```

An empty list, the default, builds exactly the cards an installation without
the setting builds.

## Claims a session was only told

A session transcript repeats what the session was given: the lines of the
rule and memory files Claude Code loaded, the beliefs the store showed it at
session start or served it in a read, its working directory, the notices the
harness wrote into its turns. A claim that only repeats one of those is no
second witness to it. Each harvest therefore sends, beside the transcript,
the list of files the session loaded (each by path and SHA-256, never its
text) and its environment paths, and extraction reads every transcript claim
against what the session was told.

Three rungs answer the question, each without a model call:

| Rung | Reads a claim as told when |
|---|---|
| `told-exact@1` | it is a told sentence, under the exact-duplicate normaliser |
| `told-contained@1` | one told sentence holds at least `extraction.told.containment` (0.8) of its content words, the same negators, and every path, id and number it names |
| `told-environment@1` | it names only the session's environment paths and states a location ("the repository is at ...") |

Every rung runs in shadow until you admit it: its readings are recorded and
counted in each extraction run (`TOLD_SHADOW`), and nothing in the store
changes. To admit one:

1. Draw a sheet of the rung's readings:

   ```bash
   particles labels sheet told-exact.csv --rung told-exact@1 --size 60 --seed 1
   ```

   Each row is a claim (`text_a`), the told sentence it was matched to
   (`text_b`) and the teller's class and label.
2. Label the rows from the top without skipping: `told` when the claim adds
   nothing to the sentence, `not_told` when it says something more.
3. Record the labels and read the bar:

   ```bash
   particles labels record told-exact.csv --question told \
       --subject told-exact@1 --audits told --bar write@1
   particles labels standings
   ```

4. When the bar reads admit, list the stamp and restart the engine:

   ```yaml
   extraction:
     told:
       admitted:
         - told-exact@1
   ```

Under an admitted rung, a told claim is still written. It is marked
`extraction:basis: told`, with the teller in `extraction:told_by` (the
document's corpus entry, the shown belief's own source, or
`harness:environment` / `harness:harness_notice`), its class in
`extraction:told_class` and the rung in `extraction:told_rule`. It is not
folded into an identical claim the store already holds. When such a twin
exists and the two are in view for the same projects, the two are linked
`CO_EVIDENTIAL`, and the query merge counts the teller once. Each extraction
run reports the marked claims by class (`TOLD_BY_STORE`, `TOLD_BY_DOCUMENT`,
`TOLD_BY_HARNESS`). `particles particle show` prints a `Basis:` line for a
told claim. Removing the four properties, and the link, undoes a marking.

Skill bodies are not deposited, so a claim that repeats a skill is read as
observed. A loaded file the store holds under neither its hash nor its path
is skipped; each run counts how many files resolved by hash, by path and not
at all.

## Cards no session has reached

A store fed by session transcripts raises curation cards faster than anyone
rules on them, and most of those cards are about claims no session has met
since they were extracted. A ruling on such a card changes nothing a reader
sees. With `curation.reach.enabled: true` the queue offers only the cards a
session has reached:

```yaml
curation:
  reach:
    enabled: true
    window_days: 90
```

A claim is **reached** when, inside the window, a session start named it, a
query or an MCP read served it, or it carries a utility event. A claim another
active claim is derived from is reached with no window. A card is **awake**
when any claim its leverage reads is reached. Two groups are awake whatever
their claims: a card that reports on the store (an uncited URL, a failed
snapshot, a rank-lift alert) and a `retracted_restatement` card.

Every other open card is **dormant**. Nothing is stored, closed or retired:

- A dormant card stays in the collection and counts as open on every surface.
  `particles lint`, `particles audit` and the open-conflict count read as
  before, and an open conflict keeps its contested badge at recall.
- `particles curate` heads the queue "N awake of M open cards" and says how
  many are dormant. `particles curate --dormant` lists them, highest leverage
  first, with the same gestures. The web UI and the Claude Code pane show the
  same line and a "Dormant cards" switch.
- `particles curate --card KEY` opens a dormant card, and every gesture on it
  works and is recorded as on an awake card.
- A dormant card is offered again on the first read after a session reaches
  one of its claims. No rebuild is needed for a showing, a served read or a
  use. A newly derived claim wakes its card at the next build.
- `particles curate --precision` shows untouched dormant cards in their own
  column, inside the denominator, so the rule cannot improve the report.

The rule is not applied, and the queue says so, in two cases. The first is a
store whose window holds no exposure row and no utility event: its sessions
are not recorded, and an empty queue would say "nothing needs you" where the
truth is "nothing is known". The second is a collection built before the rule
shipped, which does not record whether a claim is built on:
`particles curate --refresh` or the next build replaces it.

The scheduled cycle builds the collection only on a night its census runs,
weekly by default (see
[The census cadence](scheduled-consolidation.md#the-census-cadence)). On the
nights between, the queue is served from the stored collection, so a newly
derived claim can take up to a week to wake its card. `particles curate
--refresh` builds at once.

Each curation build and each `CONSOLIDATION_RUN` event records the awake and
dormant counts per kind (`curation_reach`). The setting belongs to the engine:
on a thin client it goes in the engine's config file.

## Claims sessions keep being shown

A claim every session starts from can be wrong for months if nobody reads it.
Two rules use the engine's own record of what it showed.

**Exposure counts as reliance.** A card's stakes read how much sessions rely on
the claims it touches. A claim shown to or served to at least
`curation.stakes.exposure.min_exposures` distinct sessions (default 3) inside
`curation.reach.window_days` counts as relied on, rising to full reliance at
`exposure_norm_cap` sessions (default 20). The count is of sessions, not
showings: a session that was shown a claim at start and served it by a query
counts once. Rows from a writer the engine does not trust are not read.

```yaml
curation:
  stakes:
    exposure:
      enabled: true
      min_exposures: 3
      exposure_norm_cap: 20
```

**A card for claims nobody has examined.** An `unexamined_reliance` card names
the active claims of one source that at least `curation.unexamined.raise_at`
sessions (default 10) were shown or served inside the window, that no session
was credited with using, that nobody affirmed and no operator asserted, and
that are on no other card. A claim on a duplicate, conflict or subject card is
asked about there first, and a snoozed card still counts; a card you dismissed
for good does not. Each claim's line says how many sessions were shown it and
when last.

- `affirm` records that you read the claims you name and they are right. Name
  them with `--members`; there is no whole-card default, so an affirmation
  never covers a claim you were not shown. A later claim from the same source
  that sessions keep being shown is asked about again.
- `retire` retracts the claims you name, with your `--reason`, at most
  `curation.unexamined.retire_page` (default 25) at a time. Its only grounds
  are that sessions were shown the claims and none acted on them, which a true
  background fact also meets, so `--preview` lists each claim with those
  grounds and writes nothing. `particles particle restore ID --replacement holds`
  returns a retired claim as a new active one.
- `supersede` and `retract` rule on one claim, named with `--members`.
- `snooze` puts the whole card off.

```bash
particles curate --kind unexamined_reliance
particles curate apply affirm KEY --members 1a2b3c4d,5e6f7a8b
particles curate apply retire KEY --members 1a2b3c4d --preview
particles curate apply retire KEY --members 1a2b3c4d --reason "One session's narration"
```

A claim leaves the card when it is affirmed, retired, replaced or retracted,
when it gains a use, or when its showings slide out of the window; the card
leaves with its last claim. `curation.unexamined.enabled: false` raises no such
card. Over HTTP the gestures are `POST /curation/unexamined` (`affirm`,
`retire`, `preview`).

## Reindex

When `PROVENANCE_STALE` particles accumulate, or when an extractor
upgrade lands:

```bash
uv run particles reindex                          # re-extract stale snapshots
uv run particles reindex --extractor-id <id>      # re-extract particles from one extractor version
```

Reindex is rate-limited (default 100 extractions per minute). It
respects the chunk-hash carry-forward; particles whose
source chunks didn't change skip the LLM call.

### Measure a version bump before sweeping it

An `--extractor-version` scope re-extracts every snapshot stamped with the old
version, at full price, though most bumps change one prompt section. Measure
first:

```bash
uv run particles reindex --estimate --extractor-version 0.15.0
```

The estimate prints the free work plan and the sample it would take, then asks
before spending. It re-extracts a seeded sample of the snapshots the sweep
would re-run (`reindex.estimate_sample_size`, default 12), writes nothing, and
compares each sample's new claims with its stored ones using the same judge the
curation queue uses for duplicate pairs. It reports the share of sampled
snapshots whose claims changed, with a 95% interval, the projected number of
changed snapshots across the scope, and the cost of the full sweep projected
from what the sample measured. Re-extracting unchanged text also varies from
run to run, so read the share as an upper bound. In a script, pass `--yes`;
without it a non-interactive run exits 2 and spends nothing.

From there, run the sweep, narrow it with `--entry-ids`, or skip it. Every
extraction now records which prompt sections, chunking path, vision channel and
subject gate it reached, with a hash of each one's text, so a later release can
re-run only the snapshots a bump could change. That selection,
`--only-changed-components`, is refused until a version bump has run over a
store whose snapshots carry the record.

### Append-only sources

A session transcript or an append-only archive is deposited again at every
harvest, each snapshot a longer copy of the last, and extraction reads each
snapshot as a delta: only the text after the point the previous extracted
snapshot was read to. An extractor upgrade therefore does not reach
a transcript's earlier text by itself. Reindex is how it does.

Reindex works on an append-only entry as a whole, never on one of its
snapshots. When the scope reaches such an entry, by `particles reindex
--entry-ids <entry>` or through `--extractor-version`, `--extractor-id` or
`--provider-model`, it:

1. **retires** every ACTIVE extractor claim with a source reference to the
   entry (`SUPERSEDED_BY_REINDEX`), except the restatements the re-anchor pass
   wrote, and only once every step below has succeeded;
2. **replays** the entry's extracted snapshots in the order they were
   captured: the first read whole, each later one as a delta from the one
   before it.

Each claim then cites the snapshot, and the time, that first contained its
passage. The replay costs one call per snapshot plus the new text of each, so
an entry with many snapshots costs more to reindex than a single read of its
latest one. The plan line counts the replayed snapshots. A replay that fails
partway retires nothing; run the same reindex again and it starts the entry
from the beginning.

A pending or failed snapshot the auto-discovery scope finds is extracted as
the delta it is, not replayed.

The `EXTRACTOR_VERSION` this keys on is set by the extractor's author; see
[Plugin-author guide → extractors](../plugin-author-guide/extractors.md) for
when a bump is required.

## Quality reports

```bash
uv run particles quality
```

Prints the extraction-quality dashboard: particles by status,
calibration-source distribution, corpus snapshot status, subject coverage,
recorded LLM spend, the open curation cards (offered, dormant and listed
on request) and the queue's precision. It answers "is the store growing
healthy or accumulating staleness?" No LLM calls; instant read from the DB.

The conflict line counts open INCONSISTENCY records, and says how many of
them the curation queue offers. With `curation.reach.enabled`, a card whose
beliefs no session has reached is dormant: it stays open and counted, and
`particles curate --dormant` lists it. A record opened since the newest
curation collection was built has no card until the next build.

An engine with observability on exports the same figures as metrics on a
schedule, so a dashboard can chart them over time (see
[Observability](observability.md)).

## How often to run lint

- After every batch deposit + extract; `lint` catches structural
  errors immediately.
- Weekly for `--semantic`; it's the LLM-expensive variant.
- Before every export; exports already run an implicit `lint
  --semantic=False` pre-pass and splice findings into the exported
  output (per-article callouts in wiki / Obsidian).

You do not have to remember any of that: `particles memory consolidate`
runs lint alongside the other maintenance passes on a schedule; see
[Scheduled consolidation](scheduled-consolidation.md).

## Fixing a misjoined Subject

The Subject resolver is fast and usually right, but when two real-world
entities share a name or acronym it can silently land them on one
Subject. The classic failure: *"AAOI"*, both the Accounting and
Auditing Organization for Islamic Financial Institutions
(Wikidata `Q5326167`) and Applied Optoelectronics (Wikidata
`Q30297735`). Every particle from either gets bound to the first
Subject the resolver picked, and the wiki article ends up confidently
claiming the audit organisation has a Texas manufacturing facility.

`particles subjects split` re-binds the wrongly-attributed particles
onto a new Subject the resolver canonicalises against the available
external KBs. The verb is metadata-only; particle confidence and
content are unchanged.

```bash
# Inspect the misjoined Subject to find the particles that belong elsewhere.
uv run particles subjects show 1a2b3c4d

# Dry-run the split; confirms the new Subject the resolver would create.
uv run particles subjects split 1a2b3c4d \
    --particle pid-aaaa1111 \
    --particle pid-bbbb2222 \
    --new-name "Applied Optoelectronics" \
    --dry-run

# Apply.
uv run particles subjects split 1a2b3c4d \
    --particle pid-aaaa1111 \
    --particle pid-bbbb2222 \
    --new-name "Applied Optoelectronics"
```

If you already know the correct external identifier and want to
sidestep the resolver's search (avoiding the same wrong-match that
created the problem), pass `--new-external-id` instead:

```bash
uv run particles subjects split 1a2b3c4d \
    --particle pid-aaaa1111 --particle pid-bbbb2222 \
    --new-external-id wikidata:Q30297735
```

**What to run next:**

- `particles export <format>`: re-render Obsidian / wiki / Logseq
  with the corrected attribution. The synthesis cache
  hits on every other Subject and re-synthesises only the source +
  new Subjects.
- `particles lint` (structural): surfaces any now-stale
  `CO_EVIDENTIAL` or `CONTRADICTS` relations that the split may
  have invalidated.
- `particles query <topic>`: sanity-check that the corrected subject
  filter returns what you expected.

`particles extract --all-pending` is **not** the next step. The
split is metadata-only; extraction had nothing to do with the
mis-binding the operator just corrected.

The source Subject is preserved with its remaining particles even
if every particle was moved off it; empty Subjects survive the
split for audit-trail reasons.
