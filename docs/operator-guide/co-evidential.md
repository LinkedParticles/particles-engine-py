# Co-evidential curation

Two particles are **co-evidential** when they assert the same underlying
claim: paraphrases drawn from different sources. Linking them
(`CO_EVIDENTIAL`, §6.10) collapses the duplicate at query time so a claim
backed by five sources counts as one well-supported claim, not five
competing ones. It changes what
[a query returns](../user-guide/querying.md#ranking-what-the-sdk-actually-does)
without changing any stored confidence.

Finding those pairs is the job of `particles links suggest`.

!!! info "Migration: candidates moved out of `lint` (0.46.0)"

    Through 0.45.x, `particles lint` emitted one INFO
    `CO_EVIDENTIAL_CANDIDATE` finding per similar pair. On a real corpus
    that was **tens of thousands** of findings (more than 96 % of all
    lint output), drowning the structural errors lint exists to surface.

    As of 0.46.0, lint no longer emits `CO_EVIDENTIAL_CANDIDATE` at all.
    Candidate proposal is now `particles links suggest`. Any script that
    parsed `lint` JSON for `CO_EVIDENTIAL_CANDIDATE` entries must switch
    to `links suggest --output-format json`.

## "I ran `links suggest` and got 22,000 candidates: what now?"

A five-figure candidate count is normal for a large corpus and is **not**
a problem to fix by hand. The point of the verb is that you never run
22,000 `links add` commands. Instead you let an LLM judge the pairs in
batches and auto-link only the confident paraphrases.

The workflow has three gears:

| Command | What it does | Cost |
|---|---|---|
| `links suggest --subject "<name>"` | List candidate pairs with a claim linked to one Subject. No LLM, no mutation. | Free |
| `links suggest --all --llm-judge` | Batch the candidate pairs to the LLM and label each pair `PARAPHRASE` / `DISTINCT` / `UNSURE`. No mutation. | ~cents per Subject |
| `links suggest --all --llm-judge --apply --yes` | Same, then auto-link every `PARAPHRASE` pair whose claims share a Subject. `DISTINCT` / `UNSURE` are reported but never linked. | ~cents per Subject |

### Start narrow

Pick one noisy Subject and look before you leap:

```bash
particles links suggest --subject "1 Pfennig (1948-1950) GDR"
```

Each line is a candidate pair with its cosine similarity. If the pairs
look like genuine paraphrases, judge them:

```bash
particles links suggest --subject "1 Pfennig (1948-1950) GDR" --llm-judge
```

Each pair now carries a verdict. When you trust the verdicts, apply:

```bash
particles links suggest --subject "1 Pfennig (1948-1950) GDR" --apply
```

`--apply` implies `--llm-judge` and links only the `PARAPHRASE` pairs.
Each link it writes is recorded as a `RELATION_ADDED` operator event naming
both beliefs, with `created_by: LLM_JUDGE`, the judge that decided it
(`decided_by`) and the run that applied it (`run_id`). Every link one `--apply`
writes shares that run id, so `particles events list --type RELATION_ADDED`
shows what a run linked, and `particles links remove` undoes a link.

### Then go wide

Once you trust the workflow on a few Subjects, run the whole corpus:

```bash
particles links suggest --all --llm-judge --apply --yes
```

The `--yes` is required because `--apply` refuses to link more than
`links_suggest.apply_confirm_threshold` pairs (default 10) without
explicit confirmation, a guard so a stray invocation can't link
thousands at once.

## Pairs across Subjects

Extraction can file one claim under different Subjects. "The particles
database is located at …/particles.db" was found eight times on one store,
linked to `Jeff`, `particles.db`, `particles-engine-py` and the path itself. A scan
that compares claims only within a Subject never puts two of those copies side
by side.

`links suggest` therefore compares every eligible claim with every other,
whatever its Subjects.
The rules that make a pair a candidate are unchanged: the similarity floor,
not already linked, the same stance holder, and not a generic statement beside
an instance. Each pair is reported once, under the first Subject its two
claims share. A pair whose claims share no Subject is reported in a final
group with no Subject and carries `cross_subject: true`; `--subject X` keeps
the pairs with at least one claim linked to X.

Two things treat these pairs differently:

- **`--apply` does not link them.** A pair that shares no Subject reaches a
  curator through a duplicate card only, so `--apply` does not send it to the
  judge either. The report says how many such pairs it left. `--llm-judge`
  alone judges them like any other pair. The same holds
  for `links dedup --reread` and for the automatic links of restatements from
  another source, whose admissions were measured on pairs that share a
  Subject.
- **The curation card names every Subject.** A duplicate card lists the
  Subjects its pairs were found under first, then every other Subject a member
  is linked to, and its line says when the claims were filed under different
  subjects. `particles curate` prints how many groups join such claims.

A curator's merge links the claims and changes no claim's Subjects. Whether two
Subjects are one entity is decided on the Subject merge surface, not here.

`links_suggest.cross_subject: false` restores the per-Subject scan. It is an
off switch, not a tuning knob.

## Exact duplicates: `links dedup`

The candidates above are *near*-duplicates and need judgment. A large share of
a real store's duplicate mass needs none: the same sentence, byte for byte,
extracted again from a re-fetched snapshot. `particles links dedup`
collapses those
and only those.

```bash
particles links dedup                  # read-only census; writes nothing
particles links dedup --apply          # merge (needs the config opt-in below)
```

**The predicate is exact content equality: a SHA-256 comparison.** There is no
similarity threshold and no LLM call, and this is permanent rather than
conservative-for-now. The hash is taken over the *normalized* string (runs of
whitespace collapsed, a sentence-final period trimmed, and typographic variants
read as one spelling: double quotation marks dropped, curly apostrophes, dashes
and the ellipsis written one way; wording and case untouched), which is the
same key extract-time suppression uses, so what the
store refuses to mint twice is exactly what this verb can still clean up. On a
27,008-belief store the normalization is worth 3 groups out of 206 (all
trailing-period twins); it is here so `--apply` reporting "0 groups" means the
store is clean, not that the mop was keyed one notch tighter than the guard.
Measured across 38,069 candidate pairs on a real store,
byte-identical content sits at cosine exactly `1.000000` while the highest
non-identical pair is `0.998920`; but *below* identity, cosine does not order
duplicate-likelihood at all: the 0.97–0.99 band hand-scores **worse** (56.7 %
true duplicates) than the 0.95–0.97 band beneath it (73.3 %), and the worst
false positive (`claude-opus-4-6` vs `claude-opus-4-5`) sits at **0.9951**,
above where anyone would set a "very high similarity" threshold by intuition.
That is why there is deliberately no middle tier: everything short of identity stays
advisory under `links suggest`.

**What a merge does, and the three things it never does.** Per group (one
content hash, N ≥ 2 ACTIVE copies), a survivor is elected deterministically
(subject-linked before subject-less, then earliest `asserted_at`, ties broken
by smallest id), linked
`CO_EVIDENTIAL` to each redundant copy with `created_by = EXACT_DUPLICATE`, and
those copies transition `ACTIVE → SUPERSEDED` with `status_reason =
DUPLICATE_MERGED`. One `DUPLICATES_MERGED` operator event per group records the
survivor, every superseded id, and the config in force. It never **deletes**:
supersession is a ledger transition, so every copy stays readable via
`particle show` and recoverable from the event. It never **mutates the
survivor**, and it never touches a non-truth-apt or non-asserted particle.

Because the merge is idempotent (a merged copy is no longer ACTIVE), a second
run is a no-op.

!!! info "`links dedup` is the mop; the leak fix is automatic"

    `links dedup` cleans up duplicates that already exist. It does not stop
    new ones, and on a store fed by the [Claude Code
    harvest](../user-guide/claude-code.md) the mass regrows fast, measured at
    **15.8 % of everything extracted** over an eight-day window, because every
    re-deposit of a memory file or transcript re-extracted claims the store
    already held verbatim.

    Since 1.90.0 that leak is closed:
    extraction no longer mints a particle whose claim is already held by an
    ACTIVE particle with the same subjects and `stance:holder`. The new
    source's provenance ref is appended to the existing particle instead, so
    nothing is lost, and `particles extract` reports the count
    (`Extracted 3 particles (12 duplicate(s) suppressed).`). It is **on by
    default**: unlike `--apply` above, it only declines to *create*, so a
    suppression cannot drop a distinct fact. Turn it off with
    `extraction.duplicate_suppression.enabled: false`.

    On a current store you should therefore need `links dedup` once, for the
    backlog.

!!! warning "Read this before turning it on"

    Merging removes N−1 provenance refs from the **ACTIVE-only** read surface.
    The corroboration is not destroyed (it moves onto the `CO_EVIDENTIAL`
    edges and stays walkable from the survivor), but a consumer that counts
    corroborating sources by reading ACTIVE particles *without following
    relations* will see fewer. Audit any such consumer first. On the dogfood
    store every duplicate group had more than one distinct provenance ref, so
    this is the expected case, not an edge case.

**Coverage is partial, by design.** Copies carrying **no Subject** *are*
reached (
the Subject is an election preference, not a membership gate), but copies whose
Subjects **disagree** are never one group; non-`FALSIFIABLE` particles are
excluded by the truth-apt
gate; and identical text held by *different* `stance:holder` principals is
never merged. Note `--subject <id>` necessarily excludes subject-less copies (an
orphan is in no Subject), so a whole-store run is the superset. Expect
`links dedup` to collapse the truth-apt exact duplicates that agree on their
Subject (or have none), not "all duplicates".

### Config

Auto-merge is the only store-mutating curation path, so it is **off by
default** and stays off across upgrades. `--apply` refuses to write until you
opt in:

```yaml
links_suggest:
  auto_merge:
    enabled: false   # set true to permit `links dedup --apply`
    max_per_run: 500 # cap on groups per run; the remainder is disclosed
```

The dry run needs no opt-in. A capped run reports how many groups and copies
remain rather than reading as a complete cleanup; re-run to continue.

### Reverting: `links unmerge`

Every merge is undoable with one command.
Find the
group's event, then revert it:

```bash
particles events list --type DUPLICATES_MERGED
particles links unmerge <event-id> --dry-run   # plan: what comes back, what doesn't
particles links unmerge <event-id>             # asks before writing
```

The undo is *exact* rather than approximate: the retained copies return to
ACTIVE **keeping their ids** and with their `status_reason` cleared, only the
merge's own `EXACT_DUPLICATE` links are dropped (a co-evidential link you or
the judge made on the same pair survives), and the survivor is never touched.
Running `merge` and then `unmerge` therefore leaves the store exactly as it
started: no
new rows, no tombstones.

To undo a whole run rather than one group, use `--run <run-id>`; every event
a single `--apply` writes carries the same run id. Merges recorded before run
ids existed are reachable with `--since <ts>` (optionally `--until <ts>`).

!!! note "Copies that moved on are skipped, not restored"

    If a copy changed since the merge (an earlier partial revert brought it
    back and something later retracted it), the revert names it and moves on
    rather than overturning the later decision. The rest of the group still
    restores; one drifted row never blocks the others. Re-running is safe:
    everything already ACTIVE is skipped.

`links unmerge` is **not** gated on `auto_merge.enabled`. That flag authorizes
merging, so switching it off after a run you regret must not also take away the
cleanup. Note the revert is not durable against the *next* `links dedup
--apply`, which will re-merge the same identical-content copies. If you reverted
because the merge was wrong for this store, turn `enabled` back off.

## Reworded copies of one passage: `links dedup --reread`

Before 1.166.0 a session transcript's later snapshots re-read text the store
had already extracted, and the extractor wrote the same passage again in other
words: "There are three commits on branch fix" beside "Branch fix has three
commits". Each such pair is two readings of one passage, not two sources
agreeing, so linking them would overstate the evidence. `links dedup --reread`
keeps the first reading and supersedes the second, exactly as `links dedup`
does for identical text.

Because the wording differs, no key decides these pairs. A model does, behind
three steps:

```bash
particles links dedup --reread                       # census and cost estimate; writes nothing
particles links dedup --reread --judge               # paid: asks the questions, records the answers
particles links dedup --reread --sheet pairs.csv     # every SAME verdict, for you to label
particles links dedup --reread --labels pairs.csv    # scores your labels against the bar
particles links dedup --reread --apply               # merges from the recorded answers; no model call
```

**Which pairs.** Two ACTIVE claims the duplicate finder proposed, whose every
source reference names one append-only entry, read from different snapshots of
it, with one holder and different text under the duplicate key. Pairs from one
snapshot, pairs whose claims also cite another source, and pairs from editable
notes are left as curation cards.

**Which questions.** The pairs form groups. Each group keeps its first reading
(the claim whose earliest snapshot was captured first) and asks the question of
every other member against that claim directly, so no copy is ever retired
under a claim it was not compared with. A member that shares a snapshot with
the first reading, or carries a Subject the first reading lacks, is not asked.

**When a copy merges.** The duplicate judge answered that the two are one
claim, the update reading did not answer that the later one changes the
earlier one's value ("three commits" against "four commits"), no contradiction
between them is on record, a `links unmerge` has not restored the copy, and the
pair's similarity stratum is admitted. Each answer is kept in the probe ledger,
so `--apply` reads them and calls no model, and a second `--judge` run asks only
what is still unanswered.

**Admission.** `--apply` also needs `links_suggest.reread.admitted`, which is
`none` until you set it. Label the sheet from the top (its order is a stable
shuffle, so the first rows are a random sample) by writing `same` or `different`
in the `label` column, then run `--labels`. A stratum passes when at least 100
labelled verdicts give a 95 % Wilson lower bound of at least 0.95: 100 correct
out of 100 passes, 99 out of 100 does not, and one mistake is allowed from 110
labels. The two strata are `high` (similarity 0.97 and above) and `low`; set
`admitted: high` when only the first passes, `all` when both do. The report also
prints the precision of the whole rule, guards included, for the rows you
labelled.

**Cost.** The census prints the estimate before anything is asked: on the
2026-10-23 measurement about 1,060 questions, roughly US$0.20 at the configured
`claude-haiku-5-5` and under US$2.50 if every call spent its full output budget.
`--judge` prints it again and asks before the first call (`--yes` skips the
prompt). When it finishes it prints the `LLM usage:` line and records the run's
measured spend as an `EXTRACT_RUN` event with route `reread-judge`, so the
recorded-spend line in `particles quality` and the digest counts it.

**Undo.** A re-read merge is a `DUPLICATES_MERGED` event with basis
`reread_judged` and a run id, and `links unmerge --run <run-id>` restores it,
dropping only the merge's own `REREAD_DUPLICATE` links. Unlike an identical-text
merge, a reverted re-read pair is never merged again by the next `--apply`.

## Restatements from another source: automatic links

When a new session, file or page states a fact the store already holds in
other words, extraction writes a second belief. Where you have admitted the
duplicate judge for a similarity band, the engine links such a pair on its
own: right after each snapshot is extracted (for that snapshot's new claims),
and in the nightly consolidation pass `restated_links` (for the pairs already
stored). Both beliefs stay active, and an answer shows the pair once. A link
the judge made adds no confidence to the pair's merged value, so two sources
that may be copies of one another never read as two observations.

A pair is put to the judge only when it is one the duplicate cards would
carry, its two claims come from two different sources, its cosine is in an
admitted band, and nothing stands between them: no open conflict, no recorded
contradiction, no split or dismiss you made on a card, no link you removed,
and (on a rescoped store) no difference in which projects can see each claim.
A pair whose claims name different version numbers, paths or other
identifiers is never asked. A claim makes at most one link a run, and a claim
joining an existing group is also checked against the group's representative
claim, so a chain of near matches cannot pull an unrelated claim in.

**Admission.** Nothing is asked or linked until you set
`links_suggest.cross_source.admitted`, and only after your labels of that
band's `SAME` verdicts on pairs from two different sources clear the bar: at
least 100 labels with a Wilson lower bound of 0.95.
`scripts/measure_cross_source_duplicates.py` draws the sample from a copy of
the store and asks the judge; `scripts/reread_label.py` walks the sheet it
writes. The admission is tied to the judge's prompt
(`links_suggest.cross_source.admitted_stamp`): after a prompt change nothing
is linked until the band is labelled again.

**Undo.** Each link is a `RELATION_ADDED` event with `created_by LLM_JUDGE`
and a run id. `particles links remove <a> <b>` removes one, and a pair whose
link you removed is never linked again automatically.

## Tuning

All knobs live under `links_suggest` in `config.yaml`
(see [Configuration](configuration.md)):

| Key | Default | Effect |
|---|---|---|
| `candidate_threshold` | `0.92` | Cosine-similarity floor for proposing a pair. Higher = fewer, more obvious candidates. |
| `max_cluster_size` | `50` | Candidate clusters larger than this fan out across multiple LLM calls; a transitive cluster is never split. Fan-out emits a `WARNING` in the report. |
| `apply_confirm_threshold` | `10` | `--apply` over this many pairs needs `--yes`. |
| `cross_subject` | `true` | Compare claims whatever their Subjects. `false` restores the per-Subject scan. |
| `min_threshold` | `0.5` | The lowest `threshold` a request may pass. A lower one is refused (HTTP 422), because the store-wide scan would return most pairs in the store. |
| `max_pairs` | `250000` | The scan stops once it has found this many similar pairs, and the report says so. |
| `max_judged_pairs` | `10000` | The most pairs one request sends to the LLM judge. Pairs that share a Subject go first; the rest keep no verdict, and the report says how many. |
| `auto_merge.enabled` | `false` | Permits `links dedup --apply` to write. Off by default, permanently; a stock install never auto-mutates a store. |
| `auto_merge.max_per_run` | `500` | Cap on **groups** merged per `links dedup --apply` run. A capped run discloses the remainder. |
| `reread.admitted` | `none` | Similarity strata on which `links dedup --reread --apply` may merge: `none`, `high` (0.97 and above) or `all`. Set it only after your labels clear the bar. |
| `reread.max_judged` | `2000` | Questions one `--reread --judge` run may ask. A capped run says how many remain. |
| `reread.judge_batch` | `25` | Pairs per duplicate-judge call (also used by the automatic links). |
| `cross_source.admitted` | `none` | Similarity bands in which restatements from another source are linked automatically: `none`, `high` (0.97 and above) or `all`. Set it only after your labels clear the bar. |
| `cross_source.admitted_stamp` | the measured judge | The judge prompt the admission was measured on; a different prompt links nothing. |
| `cross_source.max_per_snapshot` | `25` | Judge questions one snapshot's extraction may ask; the rest wait for the nightly pass. |
| `cross_source.max_per_run` | `500` | Judge questions one nightly pass may ask. A capped pass says how many remain. |

!!! note "Renamed config key"

    `candidate_threshold` was `lint.co_evidential_candidate_threshold`
    before 0.46.0. The old key is still read for one minor cycle and
    logs a deprecation warning on load; update your `config.yaml` to
    the new key to silence it.

## Surfaces

- **CLI**: `particles links suggest` (all three modes; `--apply` here) and
  `particles links dedup` (exact-duplicate auto-merge, and with `--reread` the
  judged merge of reworded re-reads; local store only).
- **HTTP**: `POST /links/suggest` mirrors the CLI, including `--apply`
  (pass `{"mode": "APPLY", "confirmed": true}`). Returns `409` when
  `APPLY` exceeds the confirm threshold without `confirmed`.
- **MCP**: the `links_suggest` tool exposes **report mode only** (the
  MCP surface is read-only);
  agents surface candidates, the operator applies them via CLI/HTTP. The
  full read-tool list is in
  [User guide → MCP server](../user-guide/querying.md#mcp-server).

## What's deferred

- **Linking pairs across Subjects automatically.** A pair whose claims share
  no Subject reaches a curation card only. A band of them is linked
  automatically once owner labels of that population clear the admission bar.
- **AUTO_CLUSTER_V1.** Full transitive-closure clustering with persisted
  cluster IDs (§ Deferred)
  layers on top of this verb; `--apply` today is pair-wise, not
  cluster-wise.
- **Auto-merging *near* duplicates in general.** `links dedup` handles exact
  identity, `--reread` handles two readings of one append-only passage, and
  the automatic links handle restatements from another source in the bands
  you admit. Anything wider needs the LLM judge's own precision measured
  against a hand-labelled sample of that population
  (§ Deferred).
- **Ambiguous-home orphans.** When an identical-content group offers subject-less
  copies more than one candidate Subject, `links dedup` declines to guess and
  merges them only among themselves,
  so the group keeps two survivors of identical text.
