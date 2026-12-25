# Tuning

The single number queries actually rank by is **`effective_confidence`**:

```
effective_confidence = confidence.value
                     × extractor_trust_weight
                     × source_trust_rank
                     × recency_factor
```

Four things you tune. For what each factor *means* rather than how to set
it, see [User guide → concepts → confidence](../user-guide/concepts.md#confidence);
for where the number lands in a result list, see
[User guide → querying](../user-guide/querying.md#ranking-what-the-sdk-actually-does).

## Extractor calibration

`confidence.value` is stored **as calibrated at extraction time**:
when the extractor carries an active calibration, the
per-extractor temperature is applied to the raw
self-reported value before storage (`sigmoid(logit(raw) / T)`, logit-space)
and the particle is stamped `CALIBRATED_BENCHMARK` with a
`calibration_ref` audit trail. The calibration is built from benchmark suites:

```bash
uv run particles extractor calibrate <extractor-id>
```

Three things to know before you run it:

* **It reads its own suite family, not the benchmark suites.** The default is
  `tests/benchmark/calibration/`, whose gold sets deliberately name
  only *part* of what an extractor emits so the fit sees both a correct and an
  incorrect label. A §13.3 suite under `tests/benchmark/suites/` wants the
  opposite (total gold coverage, or it scores its extractor down on precision),
  which is exactly the all-matched label set a temperature cannot be fitted
  from. `extractor benchmark` never reads the calibration directory, and
  `extractor calibrate` never reads the benchmark one.
* **The verb refuses to store a fit it cannot believe**, and prints why. Four
  conditions: degenerate labels (everything matched, or nothing did), a
  temperature on an optimizer bound, fewer than two distinct *movable*
  confidences, and a fit that does not actually reduce calibration error. The
  first is a property of the suite and you can fix it by authoring a partial
  gold set; **the last two are properties of the extractor** and no suite will
  clear them. An extractor that states `1.0` on most of its output has almost
  nothing temperature scaling can act on; those values are exact fixed points,
  so they are dropped from the fit and the run reports how many.
* **A fit must also hold up out of sample, and needs recorded benchmark runs
  to show it**. Before persisting, the verb applies the fitted
  temperature to every recorded `extractor benchmark` run under
  `benchmark.runs_dir` for the same extractor, extractor version and extraction
  `provider:model`, and refuses the fit when calibration error over those
  claims rises. With no such run it refuses as well. Run the benchmark first,
  under the same configuration:

  ```bash
  uv run particles extractor benchmark <extractor-id> --runs 3
  uv run particles extractor calibrate <extractor-id> --runs 13
  ```

  The check reads files, so it costs nothing. It exists because the in-sample
  check cannot see the failure it catches: a temperature fitted on the hedged
  prose of the calibration suite passed every in-sample condition and still
  raised calibration error on flatly stated articles, for every model measured
  ([provider survey 2026-10](../benchmarks/provider-survey-2026-10.md#the-production-calibration-held-out)).
  `particles extractor calibrations <extractor-id>` prints each record's
  held-out figures, or marks a record persisted before v1.168.10 as never
  checked out of sample. Retire such a record with `particles extractor
  calibration-forget` if its held-out figures would not pass.
* **Any calibration fitted before v1.115.0 is inert.** Those fits were built
  on a labelling bug that forced every one of them to the bound; they are
  reported as `NOT APPLIED` by `particles extractor calibrations
  <extractor-id>` and the affected pairings mint `EXTRACTOR_DIRECT` particles
  until re-fitted. Particles already stored keep the confidence they were
  minted with; `particles reindex --extractor-id <id>` re-mints
  them.
* **A calibration applies only under the extractor version it was fitted
  under** (v1.169.2). A prompt change can reverse what a temperature
  does: measured on recorded general-extractor runs, a temperature fitted
  under 0.16.0 improves held-out 0.16.0 runs and raises 0.15.0's calibration
  error from 0.021 to 0.096. After an extractor upgrade the record stays
  stored, the pairing mints `EXTRACTOR_DIRECT` particles, and `particles
  extractor calibrations <extractor-id>` lists it as `NOT APPLIED (fitted
  under 0.15.0, running 0.16.0)`. A record persisted before v1.169.2 carries
  no version and is listed as fitted under an unknown version, also not
  applied. Re-fit under the running extractor with `particles extractor
  calibrate <extractor-id> --regenerate`, which needs recorded benchmark runs
  of the new version for its held-out check, or retire the record with
  `particles extractor calibration-forget`.

The scalar is stored in the `extractor` table. If an extractor
systematically overconfidences, calibration pulls it back. If it
underconfidences, calibration pushes it up.

Two timing consequences:

- **Calibrate extractors *before* extraction volume accumulates.**
  Cross-extractor confidence comparability depends on each particle
  being stored under a fitted calibration; particles extracted before
  the fit keep their raw values forever.
- **Recalibration propagates only through re-extraction.** A particle
  keeps the calibration in force at its creation; re-running
  `extractor calibrate` affects future extractions only (and chunk-hash
  carry-forward deliberately skips unchanged chunks on reindex). For a
  live, store-wide correction of an extractor you no longer trust, use
  `trust_weight` below; that is the read-time lever.

## Extractor trust weight

Per-extractor multiplier in `[0.0, 1.0]`, stored in the `extractor`
table. Each extractor ships its own default (its `DEFAULT_TRUST_WEIGHT`,
or 0.7 when it declares none), written when the extractor is first
registered. Drop a misbehaving extractor's weight to
demote its claims without dropping them entirely:

```bash
uv run particles extractor trust-set <extractor-id> 0.5
```

The design forbids *increasing* trust weights above the SDK default
(demotion-only): the SDK is meant to ratchet trust down based on
observed inconsistencies, not up based on hope.

### Conformance trust cap

Opt-in (default **off**): an extractor whose last
`extractor conform` run showed a *genuinely evaluable* REQUIRED failure has
its **effective** trust weight clamped at query time, closing the loop
between the conformance report and the live trust lever, without
touching the stored `trust_weight` and without making conformance a CI gate
(report-only stance is preserved). The fixtures those reports run
against are authored per extractor; see
[Plugin-author guide → conformance](../plugin-author-guide/conformance.md).

```yaml
conformance:
  trust_cap:
    enabled: true       # default false → byte-for-byte current behaviour
    cap_value: 0.5      # failing extractors' effective weight clamped to this
    exempt: []          # extractor ids the cap never applies to
```

Two properties make it safe to enable on a partial fixture corpus:

- **Unknown ≠ failed.** An extractor with no fixture reports "0 particles
  → REQUIRED at 0 %"; that is *unevaluated*, not a failure, and never
  clamps. Only an extractor that actually ran fixtures and missed a
  REQUIRED field is demoted, so enabling the cap does **not** clobber
  the extractors that lack fixtures.
- **Self-healing.** The clamp is recomputed every read from the stored
  verdict. Fix the extractor, re-run `extractor conform`, and the next
  run records a pass → the clamp lifts automatically. Run
  `particles extractor conform <id>` to (re)record an extractor's verdict;
  it writes the status best-effort and still works with no store (CI).

An operator who disagrees with a specific clamp adds the extractor to
`exempt` (or disables the block): an auditable config act.

## Source trust rank

Per-*source* multiplier in `[0.0, 1.0]`, evaluated at query time from
your trust statements and URL rules. Where extractor trust
demotes a *tool*, source trust demotes a *publisher*:

```bash
# Demote everything from one domain
uv run particles trust set sketchy.example 0.2

# Or a URL-pattern modifier stacked on top
uv run particles trust set --modifier '/sponsored/' -- -0.3
```

A source with **no** applicable statement or rule is strictly neutral
(factor 1.0): silence is not distrust, and an unconfigured store ranks
exactly as if the factor didn't exist. The same statements feed the
§6.6 conflict ladder at extraction time; since they also bite
at query, export, and federated-query time; in federated queries the
**viewer's** rules apply to every store's candidates.

`SourceTrustStatement`s take precedence over URL rules within their
domain, resolved by a four-tier cascade (first match wins):
CORPUS_ENTRY-scoped → AUTHOR-scoped → SOURCE_TYPE-scoped → the URL
baseline above. Review's PREFER rulings write CORPUS_ENTRY-scoped
statements automatically; the other scopes are written directly with
`particles trust statement-set`, e.g. trusting (or demoting)
everything by one author:

```bash
particles trust statement-set numismatics AUTHOR some-author 0.9 \
    --basis "domain expert, verified track record"
```

### Lenses: adopting someone else's trust policy

Instead of hand-building every rule, you can adopt a published **lens**:
a community's bundled trust policy, deposited as a
`TrustLensDefinition` JSON. A lens file is recognised by its contents when it
is at most 1 MiB; deposit a larger one with
`--source-type TRUST_LENS_DEFINITION`:

```bash
particles deposit ./acme-numismatics.json   # publish / materialise
particles trust lens list
particles trust lens adopt acme-numismatics
```

An adopted lens's statements, URL rules, and extractor-weight overrides
compose into the same query-time factor. Two rules govern composition:
your **local rules always win** per key, and across multiple adopted
lenses the **most skeptical value wins**. A lens can only demote sources
it explicitly names; adopting one never penalises sources it is silent
about, and unadopting (`trust lens unadopt`) restores the prior policy
exactly. Both operations are recorded in the operator event log.

An adopted lens is updated only from the source you adopted it from: deposit a
newer version from the same file path or URL and it replaces the one in force.
A lens that arrives from anywhere else under an adopted name is archived but
not used, whoever its publisher claims to be, and the extraction notes say so.
To take it, unadopt the name, run `particles reindex --entry-ids <entry>` on
the new file's corpus entry, review it with `particles trust lens show`, and
adopt it. A vocabulary document follows the same rule: while a name is adopted,
only your own `particles vocab` rulings add a version to it.

### Modality rules: reading what is arguable differently

Whether two claims may be weighed against each other is a judgment, and the
store records only a default for it: `assertion_modality`, set at extraction.
Only `FALSIFIABLE` claims are compared, superseded, or filed as an
`INCONSISTENCY`. A lens can read that default differently for its viewers with
a `modality_rules` layer:

```jsonc
"modality_rules": [
  // Inside our grading standard, a grade is settleable.
  { "scope": "url_pattern", "pattern": "pcgs\\.com", "modality": "FALSIFIABLE",
    "when": "EVALUATIVE" },
  // We do not argue with a specification's own rules.
  { "scope": "source_type", "pattern": "LOCAL_MARKDOWN", "modality": "CONSTITUTIVE" }
]
```

`scope` is `particle`, `subject`, `url_pattern` or `source_type`; `when`
limits a rule to claims whose stored default is that modality. Within one lens
the most specific matching rule decides, so a lens can carve an exception out
of its own broader rule. Across adopted lenses, a reading that withholds
adjudication wins at any scope, so adopting a second lens can only make fewer
claims arguable. An operator verdict (`particles particle reclassify`) always
wins over every lens. Particle and subject ids are local to one store, so
those rules match nothing after an interchange import.

A lens reading changes only what renders: an open `INCONSISTENCY` stops
marking a claim contested once the lens, or with no lens the stored value,
reads either side as not adjudicable,
and `particles lint` lists each claim the lens reads differently as
`MODALITY_LENS_DIVERGENCE`. It never changes what the store arbitrates, never
moves a rank or a confidence, and is never stored. To make the store itself
abstain or arbitrate, reclassify the claim.

### Contestedness: measuring how much a lens changes the picture

Once you have **two or more policies** (your local policy plus at least
one adopted lens), Particles can measure each claim's **contestedness**:
the max−min spread of its effective confidence evaluated
separately under each policy. A claim every policy renders the same way
behaves as a fact; one that swings sharply between policies is visibly
contested, and the surfaces attribute *which* policy renders what.

```bash
particles query "..." --contestedness   # per-result spread, attributed by policy
```

Contestedness is **disclosure, not a discount**: it never changes
ranking, effective confidence, or conflict resolution; it only shows you
how much your lens choices move the rendering. It is absent (not zero)
when you have fewer than two policies. The prose exporters render a
`[!contested]` callout, and `particles lint` emits a store-level
`CONTESTEDNESS_DISTRIBUTION` report, both gated by
`contestedness.callout_threshold` (default `0.2`); raise it to surface
only sharply-divergent claims, lower it to see faint divergence.

## Recency factor

Content age decay. The factor is
`max(floor, 0.5^(age_days / half_life_days))`: effective confidence
halves every `half_life_days`, never dropping below `floor`.
Configured per source-type under `content_age_decay.sources`:

```yaml
content_age_decay:
  sources:
    REDDIT_POST:
      half_life_days: 60
      floor: 0.10
    GITHUB_REPO:
      half_life_days: 365
      floor: 0.40
```

Source types that move fast (news, forum threads) decay quickly;
static documents decay slowly. A source type with **no entry** does
not decay at all (factor 1.0), and content with no known publication
date never decays; omit a source type to disable decay for it.

### Decay rules in a lens

The `content_age_decay` config above is your store's **local** decay
policy. A trust lens can also carry a fourth `decay_rules` layer, so a
community publishes its temporal judgment ("this is how fast we think
these sources go stale") alongside its trust ranks, and you adopt it the
same way (`particles trust lens adopt <name>`):

```jsonc
"decay_rules": [
  { "scope": "source_type",  "pattern": "REDDIT_POST",
    "half_life_days": 60,   "floor": 0.10 },
  { "scope": "url_pattern",  "pattern": "reddit\\.com/r/wallstreetbets",
    "half_life_days": 7,    "floor": 0.05 },
  { "scope": "url_pattern",  "pattern": "reddit\\.com/r/AskHistorians",
    "half_life_days": 1825, "floor": 0.50 }
]
```

Resolution (most-skeptical-wins, mirroring the trust layers):

- **Your local config wins** for a source type it configures; adopted
  lenses only fill source types you leave unset, and across multiple
  lenses the shortest half-life / lowest floor applies.
- A **URL-pattern rule is more specific than the source-type default** and
  overrides it in *either* direction, so a lens can make one subreddit
  *more* durable (a longer half-life) than the `REDDIT_POST` default, not
  only faster.

With no decay-bearing lens adopted, decay is exactly your `content_age_decay`
config; adopting a lens never changes a store that ignores it.

## Usefulness lens (composition)

The projection (`MEMORY.md`) and session-start digest rank by
**effective confidence**, which measures how likely a belief is *true*, not
how *useful* it is to reload. On agent-memory those pull apart: a precise
dated fact scores high but is rarely load-bearing next session, while a soft
working guideline scores lower yet governs behaviour every session. The
usefulness lens adds a **utility rank-lift** so the beliefs the agent actually
*acts on* rise to the top of what renders.

The signal is mined from the harvest, not asked for: a session transcript
records what the agent *did* (its tool calls), so a belief is credited with
utility when the session's actions demonstrably apply it (ran a documented
command, used a workaround). It is **action-based**, never inferred from your
reactions.

Ranking on the projection path is

```
rank_score = effective_confidence + rank_lift x ln(1 + reinforcement)
```

where `reinforcement` is the recency-weighted count of times the belief was
acted on.

```yaml
utility:
  enabled: true          # apply the utility rank-lift to projection/digest ranking
  default:
    half_life_uses_days: 30   # unreinforced utility fades over ~a month
    rank_lift: 0.065          # lambda: how far usefulness may reorder the head
  mining:
    behavioural_matching: true   # the use judge; off records nothing
    max_behavioural_calls: 150   # per-run cap on judge calls, both routes
# The judge's model is its own LLM purpose, llm.use_judge (default
# claude-sonnet-5-5), separate from llm.semantic_lint.
```

**Upgrading from a pre-ADR-0204 config:** `weight`, `floor` and `cap` are
retired: delete them and set `rank_lift`, or the config fails validation.
There is no automatic translation: the old parameters described a multiplier,
`rank_lift` describes an additive term, and a `weight` of 0.5 reused as a
lambda would be roughly 25x too strong. Adopted lenses carrying the old
vocabulary read as silent about utility until re-deposited.

### Calibrating `rank_lift`

`rank_lift` is the single knob, and it is worth calibrating against your own
store rather than porting a number. There is a verb for it:

```bash
particles memory sweep-rank-lift --target <particle-id> --head 60 --head 200
```

Read-only: no writes, no LLM calls, no embeddings. Name the beliefs you assert
*ought* to reach the projection head with `--target` (repeatable), pass each
head size you actually render with `--head`, and the report shows, at every
lambda on a grid: where those beliefs land, how many head slots hold distinct
content, the admissible band per surface, their intersection, and whether your
configured value sits inside it. `--format json` for machine consumption.

Store particle ids are raw UUIDs; the `p-xxxxxxxx` form you see in the digest
is an 8-character truncation behind a display prefix. `--target` accepts either
(the full UUID, the truncated form with or without `p-`, or any unique id
prefix) and resolves it against the store's ACTIVE beliefs before sweeping.

A target that matches no ACTIVE belief, or that matches more than one, **stops
the sweep with an error** rather than being scored. That is deliberate: a
target the sweep cannot find ranks nowhere, so it fails the "target reaches the
head" criterion at every lambda, and the report would come back with an empty
band on every surface: a typo rendered as "this store cannot be calibrated".
If you get `matches no ACTIVE belief`, check the id with `particles particle
show <id>`; a retracted or superseded belief is reported by name, since only
ACTIVE beliefs are ranked.

**Why you have to name the targets.** `rank_lift` is deliberately *not*
auto-fitted. Unlike the temperature fit, which minimises
a real loss against labelled benchmark answers, nothing here labels which belief
*should* occupy a head slot, so the sweep asks you, rather than inventing a
formula. Measured on a real store, every candidate formula failed: the
`effective_confidence` spread the obvious fit would key on is exactly zero
across the rendered head, because the uncalibrated-confidence
cap ties the whole head at
one value. A spread-keyed fit therefore returns `0` and switches the feature
off.

**Two things bracket the answer.** Below the band, your load-bearing beliefs
stay buried. Above it, one over-extracted belief's near-duplicates start
crowding the head, which is a data-quality signal, not a tuning signal. If the
sweep's ceiling is what is binding for you, the fix is deduplication (see
`particles links suggest`, `particles links dedup` and `particles curate`), not
a smaller `rank_lift`; tuning it down only hides the duplicates in the surface
where they are most visible. `0` disables the lift entirely.

**Check, however, that your dedup pass can reach the clusters setting the ceiling.**
On the dogfood store it could not. `particles links dedup` collapsed 181
exact-duplicate groups (775 redundant ACTIVE copies), cutting near-duplicate
mass from 16.0% to 3.1% of ACTIVE, and the ceiling *fell*, `0.0190 → 0.0165` at
`N = 200`, rather than rising.

The reason is a finder gap, not a matching-strictness one. The two clusters that
set the new ceiling are **21 byte-identical copies each** (well within an
exact-match merge's reach), but they carry 1/21 and 0/21 subject links, and the
duplicate finder iterates Subjects, which is why the verb reports *zero remaining groups*
while 211 exact-duplicate groups and 534 redundant ACTIVE copies are still
there, 87% of all redundant copies left in the store. The pass drained the
subject-linked low-reinforcement tail; the projection head is exactly where the
subject-less, highest-reinforcement copies sit.

The operational lesson: a clean `links dedup` dry run is **not** evidence that
duplicates are gone. Check the head directly (the sweep's `distinct/N` columns
are the honest signal) and treat the ceiling as a standing over-extraction
signal rather than something one dedup pass retires.

**The two edges are not symmetric.** The floor degrades gently: your target
belief slides down the head a few slots at a time. The ceiling is a cliff: on
the dogfood store one grid step past it (`0.0165 → 0.0170`) costs 19 of the
digest's 200 slots to duplicate copies, and another step costs 40. Prefer the
lower half of the intersection.

**The band belongs to the surface, not to the store.** It is a function of the
rendered head size `N`, and `N` differs per surface: the `MEMORY.md`
projection's per-section `top_k`, the digest's `mcp.recall.digest_max_beliefs`.
A larger head is stricter, because it has more room to expose duplicate pairs.
If you render several head sizes, pass all of them and use the intersection; on
a store with real over-extraction the intersection can be empty, in which case
decide which surface the value is calibrated for and record it.

For reference, on the dogfood store (61k beliefs, 2026-11-08) the monitor's
criterion (below) admits `0.038` to `0.111` at `top_k: 60`, and `0.038` to at
least `0.12` at `max_lines: 120` and `digest_max_beliefs: 200`. Earlier
measurements on the same store, before use was credited only when a belief was
shown and applied, found much lower floors and no upper edge at all.
Do not port these numbers; they are a property of that store's confidence
spread and event volume.

**If you are upgrading from `0.015`:** the default is now `0.065`. On the
shown-and-applied signal alone, use is sparse (53 of 61,007 ACTIVE beliefs on
the dogfood store carry any), and the head is a tie of thousands of beliefs at
the uncalibrated-confidence cap of 0.700. A used belief extracted at
a lower confidence needs a larger lift to pass that tie: at `0.015` none of the
13 beliefs applied outside the head in two or more sessions reached any head.
`0.065` is the log-midpoint of the `0.038` to `0.111` intersection, about 1.7×
inside each edge. It holds all 13 in every head and leaves 47% of the 60 slots
to beliefs with no use yet. An explicit `rank_lift` in your own `config.yaml`
is untouched; run `particles memory sweep-rank-lift --off-head-cohort` against
your own head sizes to see whether it sits in band.

**Check `ω` whenever you change `λ`.** If you run the owner lens,
re-run `particles memory sweep-owner-lift` after any `λ` change. On the dogfood
store in 2026-11 its binding edge is the ceiling (viewer beliefs may hold at
most half the head), not a floor, and an `ω` of `0.04` sits on that ceiling at
both `0.015` and `0.065`. Within `0.038` to `0.060` the ceiling falls to
`0.035` to `0.037`, so the two still interact.

**A `useful` press does not move with `λ`.** One `particles memory useful`
press lifts a belief with no other use by
`utility.explicit_target_lift` in the ranking, whatever `λ` is: its weight is
derived from that target and `λ` when beliefs are ranked, `w = e^{L/λ} − 1`.
The default `0.09` was chosen on the dogfood store, whose head in
2026-11 was 27 used beliefs above a tie of 7,400 at the 0.700 cap. There one
press put the prohibition and stance guidelines action mining cannot credit
(confidence 0.616 to 0.651) in the middle of the 60-head, and a belief at the
cap below the five most-used beliefs. Where a press lands depends on your head,
so check it before relying on the default:

```bash
particles memory sweep-rank-lift --press <id> --head 60 --grid-steps 24
```

The press table gives the rank each named belief would take after one press
at every `λ` on the grid, in the owner view too when an owner lens is set, and
the rank of a probe at your store's highest effective confidence. Pick the
lift (`--press-lift` tries one) at which your weakest such belief enters the
head and a probe at the cap stays out of the top few. The nightly monitor
records the probe's rank at the configured `λ`, so a change in the head shows
between checks. `utility.explicit_weight` still pins a weight instead, as it
did before; a pinned weight's lift moves with `λ`, and `particles config
validate` warns.

Expect to re-run the sweep occasionally rather than once. The band drifts, and
not monotonically: on an actively growing store it moves *down* as reinforced
near-duplicate clusters accumulate (the opposite direction from the quiet-store
drift measured earlier), and a dedup pass that reaches the head can remove
the ceiling outright, as was done here.

Notes:

- **Cold start is confidence-only.** A fresh store has no utility evidence,
  so it ranks exactly as before; usefulness switches on as sessions
  accumulate. Turning the feature on later? `particles memory rebuild-utility`
  re-mines every harvested transcript so history counts.
- **Projection / digest only.** The lift never touches semantic-search
  (`query`) ranking; usefulness governs *what stays important*, not *what is
  relevant to a question*.
- **It ranks; it does not re-score.** `rank_score` is an ordering key, not a
  confidence: it is not capped at 1.0, and the confidence a surface *displays*
  is always the untouched effective confidence. Utility never edits what a
  belief claims about the world.
- **Promotion-only.** `rank_lift` is non-negative, so an unused belief is
  never pushed *down*; it simply does not receive a lift.
- **A lens can carry it too.** A `TrustLensDefinition` may add a
  `utility_rules` layer beside `decay_rules`; across adopted lenses it
  composes most-skeptical-wins (least promotion), like the other layers.

### The nightly rank-lift monitor

Calibrating once is not enough: the band moves as use accumulates, decays, or
is re-mined. Scheduled consolidation checks the configured value on every run,
without targets, against the beliefs the agent applies outside the head, and
raises a curation card when a reading newly falls out of band. It never changes
`rank_lift`. To reproduce or explore its verdict by hand:

```bash
particles memory sweep-rank-lift --off-head-cohort --head 60 --head 200
```

`--min-sessions`, `--capture` and `--entry-share` override the
`utility.monitor` thresholds for that run, and `--project KEY` reads one
project's view. See
[Scheduled consolidation → The rank-lift monitor](scheduled-consolidation.md#the-rank-lift-monitor).

## Owner-relevance lens

The third read-time axis. Truth asks *is it believable*, usefulness asks *has
it earned its place*, and this asks **is it about me**, so the slice of a
store that is about you is ranked up on the recall surfaces instead of being
drowned by domain claims about the topics you merely discussed.

```yaml
owner_lens:
  enabled: true
  subjects: ["Jeff", "Jeff Gage"]   # who the viewer is
  rank_lift: 0.04                   # omega: calibrate it, see below
```

`subjects` is a **list** because a person's Subject fragments in practice;
list every alias your store actually resolved (`particles subjects search
<name>`). Entries may be canonical names or Subject ids, and resolution is
local-only: an entry that matches nothing is logged and contributes nothing
rather than being guessed at, and if *none* resolve the lens is inert.

It lives in **your** config rather than in the store on purpose. Viewer
identity is reader-local: several contributors sharing one store each need
their own viewer, and one person with a work store and a personal store has
one viewer for both.

**Where it applies:** the `MEMORY.md` projection, the session-start digest,
and the graph view (there it decides which *nodes* survive `--max-nodes`, and
never what the graph renders as confidence). It does **not** apply to
`particles query`: that surface already has `--subject` for asking about
someone specifically; the lens exists to fix the surfaces that have no query
at all.

### Calibrating `rank_lift`

`rank_lift` ships `0.0` (the lens is inert until you set it) and has **no
recommended default**, because a viewer's share of a store varies enormously
by genre (0.2 % on a code-and-ADR store, ~5 % on one built from chat imports).

```bash
particles memory sweep-owner-lift --head 60 --head 120 --target p-4fbcc320
```

Unlike the usefulness lift, this one multiplies a flat 0/1 indicator, so it is
a **threshold over the whole cohort**: below it nothing moves, above it every
belief about you arrives in the head at once. Calibrate against the *share of
the head* your cohort takes, not against one belief's rank, which is what the
sweep reports. Prefer a value in the middle of a wide plateau over the band's
edge: a plateau is what makes the outcome robust as the store grows.

The number to have an opinion about is **amplification**: your share of the
head divided by your share of the store, which the report prints for you. A raw
`rank_lift` means nothing across stores; a ratio means the same thing
everywhere. On the reference store a 0.2 % cohort at `rank_lift: 0.04` takes
8 % of a top-60 (roughly 40×), which is a clear presence without displacing
the domain knowledge that is the rest of the store's value.

If the report says the band is **open at the top**, the upper number is where
the grid stopped, not a ceiling: every value swept passed. That is normal when
your cohort is small enough that it could never take half the head at any
plausible value. Raise `--grid-max` if you want the real ceiling, but the
amplification is the better guide.

`--target` names beliefs that must **stay** in the head, checked as a
non-regression against `rank_lift: 0.0`. A target that was already outside the
head before the lens existed is reported in its own section rather than
silently emptying the band; that is a real regression, but not one this lens
caused.

## Exact identifier-token addend

A sentence encoder places "RFC 9110" next to "RFC 9112": the digits that tell
two records apart carry almost no weight in the vector. On the reference store,
questions that named a record by number found none of that record's beliefs in
the 40 the answer step reads for 15 of 26 such questions. This knob adds a
lexical part to relevance for those questions only.

```yaml
query:
  exact_token_weight: 0.1     # mu; 0.0 (the default) is off
  exact_token_min_length: 3   # shortest digit-bearing token that counts
```

A question's **identifier tokens** are its words that contain a digit and are
at least `exact_token_min_length` characters long: `REQ 0251`, `REQ-0251` and
`#0251` all yield `0251`, and `1.231.0` is one token. Each particle gains
`exact_token_weight` times the share of those tokens its own text contains,
added to its rank score before the top-k cut. A question with no identifier
token ranks exactly as before. The lift orders results only: the reported
effective confidence, `min_confidence` and the relevance floor are unchanged.

**It is off by default, and the value is yours to measure.** The reference
store chose 0.1 on a held-out set of real questions: questions naming a record
reached a belief about it in 26 of 29 cases (14 of 29 without the lift),
refusals on those questions fell from 9 to 2, and the other questions' top 10
stayed nearly intact. That evidence comes from one store. Re-run the sweep on
yours with `scripts/bench_lexical_leg.py addend` before relying on a value.

**What it costs.** A common number in a question lifts every particle that
states it: a year such as `2026` appears in about 4% of the reference store's
beliefs, so a question carrying one re-ranks its whole top 40 toward them. A
store that has no use for this should leave the weight at 0.

**What it does not reach:** a record named without its number ("the
HTTP semantics RFC"); an identifier shorter than the minimum (`PR 12`, unless
you set the minimum to 2, which also lets small counts such as "top 40" lift);
a number written differently from the question (leading zeros are significant,
so `0696` does not match `696`, and `v1.231.0` does not match `1.231.0`); and a
particle with no stored embedding, which is never a candidate at all.

It applies wherever a question ranks beliefs: `particles query`, the MCP
`query` tool and the recall hook, the graph view's query scope, and a
projection section whose query carries an identifier token. The session-start
digest ranks without a question and is unaffected. A federated query applies
the viewer's weight to every store's candidates.

## Cross-exporter quality threshold

`min_particle_confidence` is the universal drop-floor
honored by every exporter. Particles with `effective_confidence` <
`min_particle_confidence` are dropped from every rendered output:

```yaml
exporter_common:
  min_particle_confidence: 0.65
```

Operator runs export with `--min-particle-confidence` for
per-invocation overrides. Every exporter accepts it; see
[User guide → exporting](../user-guide/exporting.md) for the per-exporter
flag lists, and [Graph view](../user-guide/graph-view.md#options) for the
graph render's copy of it. If you are *writing* an exporter, honouring this
floor is part of the
[cross-exporter contract](../plugin-author-guide/exporters.md#cross-exporter-contract).

## Benchmark + compare

To measure whether a tuning change actually improved things:

```bash
# single extractor
uv run particles extractor benchmark numista-coin-extractor

# A/B two extractors against the same corpus
uv run particles extractor benchmark-compare \
    --extractor-id numista-coin-extractor \
    --extractor-id numista-coin-extractor-v3
```

The comparison reports precision / recall / calibration_error per
suite × extractor. Use it before rolling a calibration
or trust-weight change to verify the direction of effect.

The suites themselves are authored per extractor; see
[Plugin-author guide → benchmark suites](../plugin-author-guide/benchmark-suites.md)
for the file format and what makes a good fixture.
