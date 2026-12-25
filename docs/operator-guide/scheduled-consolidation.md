# Scheduled consolidation: the dream cycle

`particles memory consolidate` runs the cross-session memory
maintenance passes in one verb, in a fixed order, under the existing cost
caps, so "memory that tends itself" becomes a crontab line instead of four
verbs an operator has to remember to run.

The pass list, in order:

1. **Extract catch-up** *(LLM)*: extract PENDING snapshots, rule and memory
   files first, then transcripts newest session first, then everything else
   least-tried and longest-waiting first, capped at
   `consolidation.max_pending_entries` per run, or filling a nightly dollar
   budget when `consolidation.extract_budget_usd` is set
   ([A nightly extraction budget](#a-nightly-extraction-budget)). A capped run discloses the remainder and how long it has waited
   (`12 remain, oldest waiting since 2026-07-19; the next run continues`).
   See [When the backlog outgrows the cap](#when-the-backlog-outgrows-the-cap).

   **Pass 1b, embed** *(zero-LLM, capped)*: a belief written while the
   embedding encoder could not load is stored with no vector, and no search,
   duplicate finder or census reaches it. This pass embeds the oldest such
   beliefs with the current model, at most `consolidation.embed.max_per_run`
   (500) per run, and changes nothing else about them. Each filled belief
   joins this run's delta scope and the next one's, so the sweeps and the
   census below pair it against the store. It runs on structural-only nights
   too, since it makes no model call, and is skipped with the reason when no
   encoder loads. The report's `embeddings` line says how many were filled and
   how many still have no vector; `particles quality` shows the same count
   between runs. A belief that restates one already held stays a second copy
   until the duplicate finders put the pair on the curation queue.

   **Pass 1c, validity** *(zero-LLM)*: the `particles validity` pass over
   the whole store. An undated claim whose prose names one absolute date
   behind a recognised cue (`on <date>`, `since <date>`, `as of <date>`,
   `in <year>`) gets that date as its `valid_from`, so `query --during` can
   place it; a default written under an earlier cue rule is regenerated; a
   date the extractor stated or an operator set is never changed. A claim
   extracted tonight is therefore dated in the same run, and an edit to the
   cue rules takes effect on the next run. It runs on structural-only nights
   too, and commits every `validity_backfill.commit_interval` (200) writes.
   The report's `world time` line says how many claims it dated and what
   share of ACTIVE claims now carry a date; `validity_backfill.consolidate:
   false` leaves the pass to the hand-run verb.
2. **Reconcile** *(LLM, capped)*: the cross-entry document-supersession
   sweep. Each candidate pair costs one
   replacement-signal probe, spent highest-similarity-first under
   `consolidation.max_reconcile_probes`; a truncated run discloses
   "probed X of Y candidate pairs". Skipped (disclosed) on degraded runs.

   **Updates** *(LLM, capped)*: the same-subject update sweep (`particles
   reconcile --updates`) asks each qualifying pair, highest similarity first
   under `consolidation.max_update_probes`, whether the newer claim gives the
   older one's attribute a new value, and retires the older claim when both
   readings say it does. A pair is asked that question first, because two
   successive values of one attribute ("lives in Delhi", "moved to Mumbai,
   as stated in a session dated 2026-10-09") can both be true at their own
   times and so never read as a contradiction. A pair whose older
   claim records only a past value ("lived in Utrecht until 2025", "used to")
   also needs the contradiction probe to agree. Setting
   `reconciliation.update_supersession.same_slot_admits: false` restores the
   contradiction probe in front of every pair, the behaviour before 1.187.0.
   A pair qualifies only when both claims come from one source lineage and
   carry a date; in the `multi` regime the lineage must also name an author,
   a contributor set or the owner's harvest. The run record counts the
   same-subject pairs that reached that check (`update_gathered_pairs`), those
   it refused (`update_order_declined`) and, of those, the ones only the
   attribution requirement refused (`update_attribution_declined`). The report's
   update line prints the last of these, for example `200 of 200 gathered
   pair(s) declined by attribution`, so a night that probed nothing because no
   pair named its author is told from a night with nothing to probe.
   On a store with project scopes, the pairs that passed that check and were
   then declined because the newer claim is not in view everywhere the older
   one is are counted apart (`update_observer_declined`), and the update line
   prints that count when it is not zero.
   When that happens on `consolidation.update_starved_days` UTC days running
   (default 3), the run records `update_starved` (the streak's length in days
   and the run it began with), logs a warning, prints an `update starved` line
   and raises one `update_starved` card in the curation queue. A run that
   qualified a pair ends the streak. A run that skipped the pass, or whose
   gather reached no pair, leaves it as it was. Several runs on one day count
   as one day. The card stands for one streak: snoozing it keeps it away until
   the streak ends and another begins. Its remedy is to record an author on
   the sources you deposit: a text deposit (`particles deposit --text
   --deposited-by`, or an agent's key) records its depositor as the author,
   while a file or URL deposit carries only the author its source names.
   This qualifies the pairs future deposits form; stored sources keep the
   author they were deposited with. Setting the store to the `single` regime would
   also qualify the stored pairs, but it changes how every contradiction
   between sources resolves and is refused on a store with MCP writes enabled
   (see [Configuration](configuration.md)), so the card does not offer it.
   The warning never changes what the sweep does.

   **Paraphrases** *(LLM, capped)*: one value is often stated more than once
   ("the user lives in Delhi, in Lajpat Nagar" and "the user's home is in
   Delhi"). When an update retires one phrasing, this pass finds the others:
   ACTIVE claims about the same subject and from the same source lineage at a
   cosine of `reconciliation.update_supersession.paraphrase_floor` (default
   0.70) or above to the retired claim, older than the claim that replaced it.
   At most `max_paraphrases` (default 3) per retirement are put to the update
   probe against the replacing claim, and one is retired `PROVENANCE_STALE` /
   `SUPERSEDED_BY_UPDATE` only when both readings say its value changed.
   A claim the probe places in another slot, or in a slot whose
   value never changes, is left as it was, and the verdict is kept in the
   probe-verdict ledger so the pair is not asked again. A claim that only
   relied on the old value ("near my flat") is left for re-anchoring, which
   runs next. The pass walks every update retirement in the store from the
   oldest, so a long history takes several runs; at most
   `consolidation.max_paraphrase_probes` (default 30) probes a night, and a
   capped run resumes at the next retirement. `particles reconcile --updates`
   runs it after its sweep. `max_paraphrases: 0` turns it off. Skipped
   (disclosed) on degraded runs.

   **Pass 2c, re-anchor** *(LLM, capped)*: when an update retires a claim
   about the user's circumstances ("the user lives in Delhi, in Lajpat
   Nagar"), a claim from the same passage may have relied on it ("Sandeep's
   Curry House is a ten-minute walk from the user's flat"). After the move
   that claim still reads as current and is false. The pass asks one probe
   per retirement which such claims depended on the old state, has a second
   reading on `llm.verification` confirm each verdict and the restatement it
   wrote, and replaces the claim with a dated restatement ("… was a ten-minute
   walk from the flat in Lajpat Nagar, Delhi, where the user lived, as of
   2026-09-04"). The
   original is kept, `SUPERSEDED` with reason `SUPERSEDED_BY_REANCHOR`.
   A restatement never changes another belief: one that would
   contradict a standing claim, or whose checks could not run, is not written
   (the claim whose update retired the old state is not counted against it,
   when the restatement is dated before that claim),
   and the claim becomes a `stale_basis` card in the curation queue instead
   (affirm keeps it, supersede or retract replaces it). The pass resumes from
   where the last run stopped, at most
   `consolidation.reanchor.max_retirements_per_run` retirements a night
   (default 20); `particles reconcile --dependents` runs it by hand. The
   report's line reads, for example,
   `re-anchor        2 update(s) examined, 1 dependent claim(s) restated`.
   Skipped (disclosed) on degraded runs.

   **Pass 2e, restated links** *(LLM, capped, off by default)*: a claim from
   one source that restates a claim from another, in a similarity band you
   admitted (`links_suggest.cross_source.admitted`), is put to the duplicate
   judge and linked as co-evidential on a `SAME` verdict. Both claims stay
   active and the link adds no confidence. At most
   `links_suggest.cross_source.max_per_run` questions a night (default 500);
   extraction also runs it for each snapshot's new claims. Skipped
   (disclosed) while nothing is admitted and on degraded runs. See
   [Co-evidential curation](co-evidential.md#restatements-from-another-source-automatic-links).

   **Pass 2f, subject classes** *(zero-LLM, network, capped)*: a subject
   linked to a Wikidata item takes its class from the item's first
   instance-of value, read from a local cache at read time and never written
   on the subject. A class you set with `particles subjects set-class` wins,
   and both are shown. The pass fetches the cache rows that are missing, then
   the labels of class items that have none, then the rows older than
   `subjects.wikidata_class_ttl_days` (90 by default, 0 never expires),
   oldest first, up to `subjects.wikidata_class_max_items_per_run` items a
   night (default 500, 0 turns the pass off). An expired row is still served,
   with its fetch date, until a refetch replaces it. A refetch that
   `network.egress` refuses, or that Wikidata does not answer, keeps the old
   row. The report's line reads, for example,
   `subject classes: fetched 12 (11 unchanged, 1 changed); 0 left`.
   `particles subjects fill-classes` runs the same fill by hand and prints how
   many linked subjects have a class.
3. **Census** *(LLM, capped + scoped, weekly)*: the audit's contradiction
   probe + duplicate scan, capped at `audit.max_contradiction_probes` and
   scoped to what changed since the previous census (see
   [Delta scope](#delta-scope)). It runs on its own cadence, not every night
   (see [The census cadence](#the-census-cadence)).
   As in `particles audit`, a flagged pair counts only once a second reading
   on `llm.verification` confirms it (`audit.verify_contradictions`, at most
   `audit.max_contradiction_verifications` readings). The probes go out as
   one batch at half price, and the second readings follow as a second batch
   at the same rate, or one at a time at full price when the run's batch-wait
   budget is nearly spent or there are too few to batch. The
   report's contradictions line shows both counts, for example
   `contradictions   3  [first pass flagged 22 claim pairs, a second reading confirmed 4]`.
   The headline counts disagreements: confirmed pairs that share a claim
   count once.

   Under the cap, a share of it (`audit.reached_probe_share`, default 0.5)
   goes first to pairs with a claim a session was shown, served or used
   within `curation.reach.window_days`, highest similarity first, after the
   cross-scope reservation. A pair of two such claims is checked
   even when neither changed since the last census, so a stale claim that
   sessions keep reading is compared with the claims that correct it. The
   share applies whether or not `curation.reach.enabled` is on, and a store
   with no exposure record keeps the plain order. The census line counts
   these pairs, for example
   `contradiction probe capped: probed 200 of 4,812 candidate pairs (cap reached:
   audit.max_contradiction_probes = 200)` followed by
   `of them 100 of 371 pairs with a side a session reached`. Set the share
   to 0 for the order before.

   A pair the second reading rejects is often a change: one claim records a
   value the other replaced, which the second reading does not count as a
   contradiction. Each such pair, this census's and the ones the ledger
   recorded before, is asked whether a value changed, earlier claim first,
   at most `audit.max_census_change_readings` (default 25) a
   census. A pair whose two observations overlap in time is not asked. A
   change, or a fixed value given two answers, goes to pass 3b below; any
   other answer leaves both claims as they are. `audit.census_changes_to_update:
   false` turns this off.

   Every answer the probe and the second reading give is kept in the
   probe-verdict ledger, keyed by both claims' wording and the prompt's
   version. A pair already answered *no* is not asked again while neither
   claim nor the prompt has changed, and it does not count against the cap.
   The report discloses the saving, for example
   `contradiction probe: 812 pair(s) skipped as previously cleared`. The
   same ledger serves the update sweep (`particles reconcile --updates`), whose
   report gains a `previously_cleared` count. The update sweep probes its
   qualifying pairs under `consolidation.max_update_probes` in two steps.
   Near-identical restatements, pairs at or above
   `consolidation.update_probe_restatement_ceiling` (default 0.95), go after
   every other pair, because they almost never hold an update; within each
   group the pairs go by content cosine, highest first. Setting
   `consolidation.update_probe_min_gap_hours` above 0 adds a middle group:
   pairs whose two observations sit closer than that many hours go after the
   pairs dated further apart and before the restatements. It is 0 (off) by
   default. When the cap stops the sweep, the report says so on one line, for
   example `update probe: 100 of 1,002 pairs probed; cap 100 reached`, with
   the pairs left in each group, and the run record carries the same counts
   (`update_tier_pairs`, `update_tier_probed`, `update_tier_not_reached`),
   the order, and a pointer to the ledger rows that hold each probed pair's
   verdict.

   **Pass 3b, disclosure** *(zero-LLM)*: a contradiction the second reading
   confirmed between claims from two different sources becomes one open
   `INCONSISTENCY` record per disagreement. The session-start
   digest then flags every claim in it, so the agent's next session is warned
   before it repeats either one. Nothing else changes: no claim's status or
   confidence moves, and the record is resolved in `particles review` like
   any other. The pass also closes a record by itself when a side is no
   longer stated by any current source (for example, the note that was wrong
   is corrected), and replaces one whose group of claims changed; each close
   writes an `INCONSISTENCY_CLOSED` event. At most
   `consolidation.contradiction_disclosure.max_per_run` new records open per
   run (default 10), and the rest wait for the next run. The report's line
   reads, for example,
   `contradiction disclosure: opened 1 inconsistency (2 claims) for the agent (cap 10); 0 waiting`.
   Claims from one note are never opened this way, and neither is a pair whose
   claims no single project sees. `particles audit` reports what is already
   disclosed and opens nothing.

   A change the census found opens the same kind of record, marked
   `conflict:origin: census_update`, whose first line says a value changed
   between two sources. It opens after every confirmed contradiction under
   the same cap, so a change never displaces a contradiction. It retires
   nothing: in review you say which value holds, or that both do. A record
   whose change the update sweep's own gates would have accepted is marked
   `conflict:admitted: true`.

   **Pass 3c, stitch** *(zero-LLM)*: measures how the subject graph holds
   together. Every subject some ACTIVE belief names is a node, and
   every belief that names two or more subjects connects them. The largest
   connected part is the main body; every other part is an island. A belief
   whose removal would cut subjects off the main body is load-bearing. The
   pass runs over the whole store every night, writes a snapshot of the
   graph (the latest two are kept), and records where each new subject
   landed the first night it appeared. Its second half looks for a real link
   that would rejoin each stranded region, records each check's verdict, and
   raises a `stranded_region` curation card once an admitted check says yes.
   It changes no belief, subject or link; the card's gestures do.
   See [The subject graph](#the-subject-graph).
4. **Curation-queue refresh**: the queue, computed from the *same*
   card collection the census already paid for; the report ends with the
   morning's worklist. On a night without a census it ranks the last
   census's stored collection instead, with every card snoozed, resolved or
   retired since then removed.
5. **Utility mining** *(LLM, bounded)*: the pass over harvested
   session transcripts. Only beliefs a session was shown are candidates, and
   one is credited only when an LLM judge rules that the session's actions
   applied it. A literal token match nominates a candidate; it no
   longer credits one by itself, so a structural-only run credits nothing.
   The judge spends **one shared per-run budget**
   (`utility.mining.max_behavioural_calls`, 150 by default) across all
   sessions, and exhaustion is disclosed ("use-judge budget exhausted after N
   of M sessions"). The budget is spent in session order, and every session's
   judge requests go out together as one batch, so the pass waits on one
   batch turnaround however many sessions it mines.
6. **Projection re-render** *(zero-LLM)*: the `MEMORY.md` render-splice
   cycle, via the same harvest-then-render tail the SessionEnd
   hook uses. It covers only the memory directories whose installed Claude
   Code hooks name the store being consolidated. A run against any other
   store (a scratch database, a test) harvests and renders none of them, and
   the run record says why.
7. **Rank-lift monitor** *(zero-LLM, read-only)*: whether the configured
   `utility.default.rank_lift` still puts the beliefs the agent applies
   outside the head into it, in every view a session reads. It
   reports and never changes the value. See
   [The rank-lift monitor](#the-rank-lift-monitor).
8. **Closure measure** *(zero-LLM, read-only)*: the share of ACTIVE
   beliefs that carry the contested badge, counted over the whole
   store on every run, and the lifecycle transitions since the previous run
   split into autonomous and gesture. See
   [The closure measure](#the-closure-measure).
9. **Group titles**: writes a title for each group of a graph overview that
   has none, for the `graph.max_titled_anchors` most-connected subjects.
   One request per subject that has a group without a title, on
   the `llm.group_title` purpose. A request sends that purpose's provider the
   names of each group's most-linked members and the text of the claims
   chosen about them: up to 32 claims a group at the defaults
   (`graph.title_members` × `graph.title_claims_per_member`, plus
   `graph.title_joining_claims`). The claims are read across every project in
   the store, since the pass is not bound to one. A night on which every
   group has its title sends nothing. After a subject's own request the
   pass sends one request for each of that subject's groups that opens as
   its own groups and holds a group without a title, the group
   with the most lines between its groups first. The pass is last, so it is
   the first the budget skips. The
   budget is asked again before each request, most-connected subject
   first, and the run record counts the subjects and the requests it did not
   reach. The run record's `group_titles` block counts a subject's own
   groups, and its `inner` block the groups inside a crowded group. With no
   `consolidation.budget_usd` set, the pass is bounded by its shape alone:
   at most one request a night for each covered subject and one for each of
   its crowded groups. It is
   skipped with its reason when `graph.group_titles` is false, when the
   purpose has no key, or when `network.egress` refuses the purpose. See
   [Graph view → Titles](../user-guide/graph-view.md#titles).
10. **Record + report**: one `CONSOLIDATION_RUN` operator event per run,
    readable afterwards through [Auditing](auditing.md).

Each pass has a page of its own if you want to run it by hand first, or to
understand what it is doing overnight: pass 1 and 2 are the deposit → extract
→ supersede loop that [mutable local sources](mutable-local-sources.md)
depends on, pass 3's contradiction and duplicate findings are the same ones
[lint and review](lint-and-review.md) and
[co-evidential curation](co-evidential.md) surface interactively, and pass 6
re-renders the `MEMORY.md` region described in
[User guide → Claude Code](../user-guide/claude-code.md#the-memorymd-projection).

## Scheduling (launchd / cron)

On a host, cadence comes from the operating system's scheduler, and `--if-due`
makes over-scheduling harmless. There is no
`--install-schedule` verb (deliberately: writing a LaunchAgent plist is a
system-level footprint the installer never touches), so
you install the job by hand, once.

!!! info "Containers schedule themselves"

    An **opt-in** resident daemon mode is added
    (`particles engine serve … --daemon`) that runs this cycle in-process on a
    timer, because a container has neither launchd nor cron. It is a *rider*
    on the external-scheduler contract, not a replacement: everything on this
    page stands for CLI-only use and for hosts that run no daemon, and daemon
    mode is off unless you ask for it. See
    [Running in a container](container-deployment.md).

!!! warning "A scheduled job inherits nothing: bake in absolute paths"

    This is the one way to get a job that *looks* healthy and does nothing.
    A LaunchAgent runs with **no working directory** (effectively `/`), no
    shell profile, and a minimal environment. A bare `particles memory
    consolidate` therefore finds **no `config.yaml`** (so none of your named
    stores or consolidation tuning exists), resolves a relative
    `storage.database_url` against the wrong directory (so it opens an empty
    store rather than yours), and sees **no `ANTHROPIC_API_KEY`** (so every
    semantic pass degrades to structural-only). With no log paths set, the
    disclosures that would tell you all three go nowhere.

    The same trap bit the session hooks, which silently dropped
    harvests until v1.70.2 baked absolute env pins into their command
    strings. Every path and variable below is absolute for that reason;
    substitute your own, and do not shorten them to relative forms.

    **`DATABASE_URL` pins only the `default` store.** It overrides
    `storage.database_url`, and that is the `default` handle's DSN. Any other
    handle resolves from `storage.stores[<handle>]` in `config.yaml` and
    ignores `DATABASE_URL` completely (`particles/db.py`). In practice:

    - running against **`default`** (the example below): set both
      `PARTICLES_CONFIG` *and* `DATABASE_URL`;
    - running against a **named store** (`--store memory`, `--store research`):
      `PARTICLES_CONFIG` is the load-bearing pin, because the DSN comes from
      the config file; `DATABASE_URL` does nothing for that handle, and setting
      it alongside a named store is the misleading combination to avoid.

    **`PARTICLES_BLOB_DIR` matters as much as the database URL.** The corpus
    stores raw source bytes as content-addressed blobs, and
    `storage.blob_dir` defaults to the **relative** `./corpus_blobs`, so a
    process started from a different directory writes blobs somewhere else
    while happily sharing the same database. The rows then reference content
    that is not where this process is looking, and extraction fails with
    `Blob not found for hash …`. Observed in practice: deposits made from
    several git worktrees left one database pointing at blobs scattered
    across five `corpus_blobs/` directories, and blobs written inside a
    worktree that was later deleted were lost outright. Pin it absolutely
    here *and* set `storage.blob_dir` to an absolute path in `config.yaml`.

    To check a store's blobs are all reachable:

    ```bash
    # any blob directories other than the one you intend?
    find "$(dirname /Users/you/src/myproject/particles.db)" -name corpus_blobs -type d
    ```

### macOS (launchd)

Write `~/Library/LaunchAgents/dev.particles.consolidate.plist`. Two things to
substitute:

- **every `/Users/you/src/myproject` path**, with your project's absolute path;
- **the store handle**: the value after `--store` in `ProgramArguments` below.
  A *store handle* names a database: `default` is the implicit store (most
  setups have only this one), and any other handle must be declared under
  `storage.stores` in your `config.yaml` (see `config.yaml.sample`).

  Do not be thrown by `memory` appearing twice in a full command line like
  `particles memory consolidate --if-due --store memory`: the first is the CLI
  *command group*, the second would be a store that happens to be named
  `memory`. The example below uses the handle `default` to keep the two
  distinct, and because of the pin rule in the next paragraph.

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>dev.particles.consolidate</string>

  <!-- Absolute path to the venv console script; launchd has no PATH. -->
  <key>ProgramArguments</key>
  <array>
    <string>/Users/you/src/myproject/.venv/bin/particles</string>
    <string>memory</string>       <!-- the CLI command group: `particles memory …` -->
    <string>consolidate</string>
    <string>--if-due</string>
    <string>--store</string>
    <string>default</string>      <!-- the STORE HANDLE (see below) -->
  </array>

  <!-- Without these the job runs against compiled-in defaults and an
       empty store. PARTICLES_CONFIG finds your operator config; an
       absolute DATABASE_URL is required whenever the configured DSN is
       not already absolute; PARTICLES_BLOB_DIR pins the content-addressed
       blob store, whose compiled default `./corpus_blobs` is RELATIVE and
       therefore follows the process's working directory. -->
  <key>EnvironmentVariables</key>
  <dict>
    <key>PARTICLES_CONFIG</key>
    <string>/Users/you/src/myproject/config.yaml</string>
    <key>DATABASE_URL</key>
    <string>sqlite+aiosqlite:////Users/you/src/myproject/particles.db</string>
    <key>PARTICLES_BLOB_DIR</key>
    <string>/Users/you/src/myproject/corpus_blobs</string>
  </dict>

  <!-- Belt and braces: also gives relative paths a sane base. -->
  <key>WorkingDirectory</key>
  <string>/Users/you/src/myproject</string>

  <key>StartCalendarInterval</key>
  <dict>
    <key>Hour</key><integer>3</integer>
    <key>Minute</key><integer>30</integer>
  </dict>

  <!-- Cron mails you on failure; launchd does not. These files ARE your
       failure notification; the exit-code table below is only useful if
       someone reads it. -->
  <key>StandardOutPath</key>
  <string>/Users/you/Library/Logs/particles-consolidate.log</string>
  <key>StandardErrorPath</key>
  <string>/Users/you/Library/Logs/particles-consolidate.err</string>
</dict>
</plist>
```

### The API key

The semantic passes read **`ANTHROPIC_API_KEY` from the process environment**.
There is no secrets *file* and no `PARTICLES_SECRETS` variable
(`particles/secrets.py` is an internal module that calls
`os.environ.get("ANTHROPIC_API_KEY")`; it is deliberately absent from
`config.yaml`, because secrets never live in config), and **launchd does not
source shell files**: `EnvironmentVariables` is a literal key→value dict, so
pointing it at `~/.zshenv` or `~/.zprofile` sets a useless string and the job
runs key-less. Three honest options:

**1. Key in the plist** (simplest; the plist becomes a secret: `chmod 600`,
never commit it):

```xml
  <key>EnvironmentVariables</key>
  <dict>
    <key>PARTICLES_CONFIG</key>
    <string>/Users/you/src/myproject/config.yaml</string>
    <key>DATABASE_URL</key>
    <string>sqlite+aiosqlite:////Users/you/src/myproject/particles.db</string>
    <key>ANTHROPIC_API_KEY</key>
    <string>sk-ant-…</string>
  </dict>
```

**2. Wrapper script** (keeps the key out of the plist; the script is what
sources a file). Point `ProgramArguments` at the wrapper instead of at
`particles`:

```sh
#!/bin/sh
# ~/bin/particles-consolidate.sh (chmod 700)
. "$HOME/.particles-env"          # a chmod 600 file: export ANTHROPIC_API_KEY=sk-ant-…
export PARTICLES_CONFIG=/Users/you/src/myproject/config.yaml
export DATABASE_URL=sqlite+aiosqlite:////Users/you/src/myproject/particles.db
export PARTICLES_BLOB_DIR=/Users/you/src/myproject/corpus_blobs
exec /Users/you/src/myproject/.venv/bin/particles memory consolidate --if-due --store default
```

Verified to work from a stripped environment (`env -i`), which is what launchd
supplies. Note `.` (POSIX source), not `source`: the script runs under
`/bin/sh`, not zsh.

**3. No key at all.** A key-less run is *honest, not broken*: it completes,
writes its run record, and discloses the downgrade rather than reporting a
clean bill. In the log you will see

```
  semantic passes skipped: no API key (structural-only run)
```

and the structural passes (curation refresh, projection re-render) still do
their work. Choose this if you would rather not put a key on disk; see
[Degradation](#degradation-structural-only-is-disclosed-never-silent).

Install, verify, and remove:

```bash
# install (modern launchd; bootstrap replaces the deprecated `load -w`)
launchctl bootstrap gui/$UID ~/Library/LaunchAgents/dev.particles.consolidate.plist

# confirm it is registered
launchctl print gui/$UID/dev.particles.consolidate | head -20

# force one run now instead of waiting for 03:30: the real smoke test
launchctl kickstart -p gui/$UID/dev.particles.consolidate

# uninstall
launchctl bootout gui/$UID/dev.particles.consolidate
```

After the kickstart, **verify it hit your store rather than an empty one**:

```bash
# The run must appear in the store the job actually targeted. `events list`
# reads the *default* store and has no --store flag. For the `default` handle
# below, pointing DATABASE_URL at the same file the plist pins is exactly the
# check you want. (If your job targets a NAMED store, set PARTICLES_CONFIG here
# instead and give that store's DSN; DATABASE_URL cannot reach it.)
DATABASE_URL=sqlite+aiosqlite:////Users/you/src/myproject/particles.db \
  particles events list --type CONSOLIDATION_RUN --limit 1

# ...and the log should not be reporting an empty or missing store
tail -20 ~/Library/Logs/particles-consolidate.err
```

If `events list` shows no new record, the job ran against the wrong store.
Re-check `PARTICLES_CONFIG` and `DATABASE_URL` in the plist before trusting
the schedule.

### Linux / BSD (cron)

```cron
30 3 * * *  cd /path/to/project && PARTICLES_CONFIG=/path/to/project/config.yaml .venv/bin/particles memory consolidate --if-due --store default
```

`cd` covers the working-directory half of the trap, and cron mails you on a
non-zero exit (see the exit-code table below), so cron needs less scaffolding
than launchd, but set `PARTICLES_CONFIG` explicitly anyway, since cron's
environment is also minimal.

`--if-due` reads the verb's own last successful `CONSOLIDATION_RUN` event
(an interactive `particles audit` writes the same event type but does not
count; a disclosed structural-only run does, so a key-less setup retries
next interval instead of hot-looping) and exits 0 without running (one log
line, no run record) when that run is younger than
`consolidation.min_interval_hours` (default 20: daily scheduling with
headroom for clock drift). A laptop that was asleep at 03:30 can therefore
safely retry hourly; two overlapping schedules collapse to one run per
interval.

### A set time of day, with catch-up

The interval rule above measures from the last run's completion. Under a
calendar job that is harmless, because the job supplies the time of day. Under
the container daemon, which ticks hourly, it is the only cadence: each run
starts about 20 hours after the previous one finished, and the start moves two
to three hours earlier every day.

Set `consolidation.run_at` to give the cycle a time of day:

```yaml
consolidation:
  run_at: "03:30"                  # HH:MM, 24-hour clock
  time_zone: America/Los_Angeles   # IANA name; the default is UTC
```

On an engine in a container, set both in the engine's config, which is the one
consolidation runs with. A thin client compares its `consolidation` settings
with the engine's, so set the same two lines in the client's config too, or
list them in the client's `engine.tuning_drift_ignore`; otherwise
`particles hook doctor` on the client reports them as drift.

With `run_at` set, `--if-due` decides by the most recent set time (the *slot*)
instead of the interval. A run is due once the slot has passed and no run
started in the twelve hours before it. In practice:

- **Awake at the set time.** The run starts at the set time. The daemon cuts
  its hourly sleep short so its tick lands just after the slot.
- **Asleep at the set time.** The run starts at the first tick after the host
  wakes (within an hour of waking under the daemon), and the next night runs
  at the set time again.
- **A late-evening catch-up** (within twelve hours before the next slot)
  counts for that coming slot, so the slot does not run a second time a few
  hours later.
- **Several missed days** produce one run, not one per day.

Two scheduled runs always start more than twelve hours apart, and at most one
runs per slot, so a month never holds more runs than the interval rule allowed.
After a missed night, two runs (and two extraction budgets) can fall within a
day; the night before spent none. `consolidation.min_interval_hours` has no
effect while `run_at` is set, and `particles config validate` says so if you
set both.

Every run records the slot it served and how late it started
(`scheduled_slot` and `late_by_seconds` in the run record), and a skipped run
names the next slot. The weekly census counts from the slot, so a late run
does not move it to another weekday. The engine also exports the next slot as
the `particles_consolidation_next_slot_seconds` gauge for a dashboard.

!!! note "A run you start by hand counts for its slot"

    `particles memory consolidate` records its run like any other, so a run
    started at 22:00 serves the 03:30 slot and the scheduled run is skipped.
    The hand-run did the same passes, and repeating them hours later would
    spend a second extraction budget on little new material. A disclosed
    structural-only run counts for its slot too, so a key-less setup retries
    at the next slot instead of every tick. `memory consolidate` without
    `--if-due` is never gated, so it adds one run to the count.

!!! warning "Leave `run_at` unset under a calendar job"

    A launchd `StartCalendarInterval` job or a fixed-hour cron line already
    supplies the time of day, and launchd runs a missed calendar job when the
    Mac wakes. With `run_at` set to a different time as well, the job fires
    at its own hour, finds the last slot unserved, and runs then, so the cycle
    keeps the job's hour. `particles hook doctor` flags an enabled calendar
    job for the store when `run_at` is set (macOS). `run_at` is for the
    container daemon and for jobs that only retry, such as an hourly cron line.

### Exit codes (cron observability)

| Code | Meaning |
|---|---|
| `0` | Success, including disclosed structural-only runs and `--if-due` / lock skips |
| `1` | One or more passes failed (the run record is still written; stderr names them) |
| `2` | The cycle could not start (unusable store, config error) |

Cron's mail-on-nonzero fires exactly on the two conditions an operator must
see.

### Reading the logs, and knowing when a run finished

**The log files append; nothing rotates them.** launchd opens
`StandardOutPath` / `StandardErrorPath` in append mode, so every run stacks
below the last one; `cat` will show you the *oldest* run first and get less
useful over time. Use `tail`:

```bash
tail -50 ~/Library/Logs/particles-consolidate.log   # the most recent run
tail -f  ~/Library/Logs/particles-consolidate.log   # watch one finish live
```

**Is it still running?** launchd gives no completion notification, and a first
run on a populated store can take a long while (extraction backlog + the
census). Three checks, most direct first:

```bash
# alive? (silent = finished)
pgrep -f "memory consolidate"

# state, and the exit code of the last COMPLETED run
launchctl print gui/$UID/dev.particles.consolidate | grep -E "state|last exit code"

# the authoritative record, written even on partial failure
DATABASE_URL=sqlite+aiosqlite:////Users/you/src/myproject/particles.db \
  particles events list --type CONSOLIDATION_RUN --limit 2
```

`last exit code` reports the *previous* run while a new one is in flight, so
read it together with `state` (`running` vs `not running`); map the value with
the table above.

### Rotating the logs

Nothing rotates these files for you. `newsyslog.d` is the system mechanism but
needs root to install and validate, so the self-contained option (and the one
that composes with the wrapper script above) is to rotate at the **start** of
the wrapper, when no run is in flight. That ordering matters: the job is
periodic rather than long-lived, so between runs no process holds the file
open and a rename-based rotation is safe.

```sh
#!/bin/sh
# ~/bin/particles-consolidate.sh: rotate first, then run.
rotate_log() {                      # rotate_log <path> <max_bytes> <generations>
  f=$1; max_bytes=$2; keep=$3
  [ -f "$f" ] || return 0
  [ "$(stat -f%z "$f")" -gt "$max_bytes" ] || return 0
  i=$keep
  while [ "$i" -gt 1 ]; do
    prev=$((i - 1))
    [ -f "$f.$prev.gz" ] && mv "$f.$prev.gz" "$f.$i.gz"
    i=$prev
  done
  gzip -c "$f" > "$f.1.gz" && : > "$f"   # truncate in place, keep the inode
}

LOGDIR="$HOME/Library/Logs"
rotate_log "$LOGDIR/particles-consolidate.log" 524288 7   # 512 KB, 7 generations
rotate_log "$LOGDIR/particles-consolidate.err" 524288 7

. "$HOME/.particles-env"
export PARTICLES_CONFIG=/Users/you/src/myproject/config.yaml
export DATABASE_URL=sqlite+aiosqlite:////Users/you/src/myproject/particles.db
export PARTICLES_BLOB_DIR=/Users/you/src/myproject/corpus_blobs
exec /Users/you/src/myproject/.venv/bin/particles memory consolidate --if-due --store default
```

Verified behaviour: generations shift `.1.gz` → `.2.gz` → …, the count is
capped at `keep`, `.1.gz` holds the most recent content, and the live file is
truncated to zero rather than unlinked (`: >`), so anything still holding the
descriptor keeps writing to the same inode.

## Flags

```
particles memory consolidate
  --store HANDLE          # default: the default store
  --if-due                # cadence guard (see above)
  --structural-only       # skip all LLM passes (disclosed, never silent)
  --scope delta|store     # semantic-pass scope (default delta)
  --output FILE           # also write the run report as Markdown
  --format markdown|json  # terminal format (default markdown)
  --history               # print each past run's closure measure; runs nothing
  --dry-run               # price each pass from its gather; writes nothing, no LLM call
  --verbose / --debug
```

There is no confirmation prompt and no `--yes`: an autonomous verb cannot
prompt, so cost is bounded *by construction* (the existing caps plus delta
scope, and `consolidation.budget_usd` when set) and confirmation is replaced
with disclosure.

## The rank-lift monitor

The usefulness rank-lift lets a belief the agent keeps applying climb the
`MEMORY.md` projection and the digest. Whether it still does that depends on
how much use the store records, which changes as sessions come and go. The
monitor checks it on every run, in the store-wide view and in each project
view a session read through within the utility half-life.

- **The cohort** is the beliefs a session applied without having been shown
  them at session start (the session's recorded start context), in at least
  `utility.monitor.min_sessions` sessions (2). Use earned through the
  projection itself only shows the projection kept what it showed, so it does
  not count. A session with no start-context record counts for no one.
- **The floor**: the head holds at least `utility.monitor.capture` (0.75) of
  the cohort.
- **The ceiling**: at least `utility.monitor.entry_share` (0.25) of the head
  holds beliefs with no use yet. A belief earns use only by being shown, so a
  head without such slots would never admit a new one.

Each view and head size gets one verdict: `in_band`, `below_floor`,
`above_ceiling`, `no_band` (the floor lies above the ceiling), or `cold` (fewer
than `utility.monitor.min_cohort` cohort beliefs, so nothing to judge). The run
record carries the verdicts, both bands, the cohort, the share of use events
from sessions with a start-context record, and the share of recent use credit
still on ACTIVE beliefs. The report prints one line, and when a reading is out
of band, the command that reproduces it:

```
  rank-lift        λ 0.015 below the use-capture floor 0.044 (0 of 4 off-head-used beliefs in the 60-head; store-wide, -Users-me-src-app)
                   reproduce: particles memory sweep-rank-lift --off-head-cohort --head 60 --head 120 --head 200 --min-sessions 2 --capture 0.75 --entry-share 0.25
```

When a reading moves to an out-of-band verdict it did not have on the previous
run, the curation queue shows one `rank_lift` card until the readings return to
band; snoozing it covers that alert only. A verdict that was already out of
band on the first monitored run raises no card. Choosing a new `rank_lift` is
yours, with `particles memory sweep-rank-lift`; see
[Tuning → Calibrating `rank_lift`](tuning.md#calibrating-rank_lift).

`utility.monitor.max_views` (4) caps the views one run evaluates, largest
first; the rest rotate into later runs and their last reading is carried.
`utility.monitor.targets` lists beliefs whose rank is reported and whose
entering or leaving a head is disclosed; they never decide a verdict.
`utility.monitor.enabled: false` skips the pass.

## The closure measure

A store nobody curates still works: ingest runs the trust ladder, query
returns both sides of a disagreement under the contested badge, and the
curation queue stays bounded. A contradiction is only disclosed until
something closes it, though, so the share of the store under a badge can
creep upward until the badge stops meaning anything. Every run measures two
numbers so that drift is visible:

- **Contested fraction**: ACTIVE beliefs carrying the contested badge, over
  all ACTIVE beliefs. The count is store-wide on every run, whatever the
  census cadence or delta scope.
- **Autonomous share**: of the lifecycle transitions since the previous run,
  the share no explicit write caused. Three kinds count. A belief leaving
  ACTIVE is a gesture when a supersede, retract, source retract or review
  event names it, and autonomous otherwise (the trust ladder, update
  supersession, duplicate merge, re-anchor, staleness). An INCONSISTENCY
  record closed by a review is a gesture, and one the disclosure pass closed
  is autonomous. An abstraction is a gesture when the accept gesture asserted
  it, and autonomous when the abstraction pass promoted it on its own.
  Gestures include an agent's own supersede and retract writes, and the run
  record's `gesture_by_actor` keeps them apart from the operator's.

The autonomous INCONSISTENCY closures are also counted by cause, along with
the **held claims returned to the store without review** among them. Most
closes release nothing: a lapsed or regrouped census record never held a
claim. Two do. When the second reading no longer confirms a record that
extraction opened, it withdraws the record and restores the newer claim the
record was holding. When an autonomous pass has retired the stored side of a
record and nothing ACTIVE still contradicts the held claim, the release pass
returns that claim. The same holds when the stored side was retired because a
newer version of the held claim's own note no longer stated it: a record left
that way by a version before 1.195 is examined and released like the others,
provided the note has not changed again since. A note that has moved on keeps
its record for review, because the store cannot tell whether the newer text
still states the held claim.
Both the withdrawal and the release first search the store again under the
writer lock: when it now holds a claim committed meanwhile that conflicts with
the held claim, the withdrawal keeps the held claim behind a new record, and
the release pass leaves its record open for a later run.
Neither asks a person, so this is the number to watch to
see what the nightly cycle decided on its own.

The report prints these after the headline counts. The closures line appears
only on a run in which a pass closed something:

```
  contested        37 of 1204 active beliefs (3.1%) [inconsistency 35, stance 2]; previous run 3.0%
  transitions      12 since the previous run: 12 autonomous, 0 by gesture (100.0% autonomous)
  closures         3 INCONSISTENCY record(s) closed by the nightly passes [lapsed 1, withdrawn 2]; 2 held claim(s) returned to the store without review [withdrawn 2]
```

Each run's window opens where the previous run's closed, so consecutive runs
tile the event log. The run record carries the counts behind both numbers
under its `closure` key, including the autonomous retirements by status
reason and the closures by cause. `particles memory consolidate --history`
prints the series, one row per run, oldest first, with a `released` column
(`n/a` for a run recorded before the count existed). Below the table it
prints the closures since the store began, read from the event log rather
than the run records, so the runs that predate the measure count too, beside
the number of records a review resolved:

```
  Since the store began: 203 INCONSISTENCY record(s) closed by the nightly passes [lapsed 2, regrouped 2, withdrawn 199]; 194 held claim(s) returned to the store without review [withdrawn 194]; 14 resolved by review.
```

`--format json` gives the full records, with the store-wide counts under
`since_start`. The measure changes nothing in the store and moves no closure
default. The rate depends on what the store holds, so it describes this
store and says nothing general about how often a claim is released.

## The subject graph

The `stitch` pass records how the store's subjects connect, as the
run record's `graph` key, and prints one line, for example
`25,457 subjects in the graph, 37.2% on islands, 6,997 load-bearing (128 holding 10+ beliefs), 41 first placement(s), 0.9s structural`.

The graph leaves out two kinds of subject, and the record counts each apart:
a subject no ACTIVE belief names (`subjects_without_beliefs`), and a subject
named like a record id, such as `p-26e4eca9` (`id_named_subjects`).

| Key | What it counts |
|---|---|
| `subjects_in_graph`, `components` | Subjects in the graph, and its connected parts |
| `main_body_subjects`, `main_body_beliefs` | The largest part: its subjects, and the beliefs on them |
| `island_subject_share` | Subjects outside the main body, as a share of the graph |
| `islands_by_bucket` | Islands, their subjects and that share, by size in beliefs (1, 2, 3-9, 10+) |
| `pendant_regions`, `pendant_subjects` | Parts of the main body that one belief alone holds on, and their subjects (outermost parts only) |
| `load_bearing`, `load_bearing_10plus` | Beliefs whose removal cuts subjects off the main body, and those that would cut off 10 or more beliefs |
| `load_bearing_trivia` | Of the 10+ ones, those naming a record-id subject or read as session-bound. A rough count that nothing acts on |
| `first_placements_30d` | Subjects first placed in the 30 days up to the run |
| `new_subject_island_rate_30d` | Of those, the share first placed on an island, with deleted subjects counted back in |
| `new_subject_island_rate_30d_raw` | The same share over the subjects still present |
| `first_placements_deleted_30d` | Subjects first placed in the window and deleted since, by placement |
| `left_main_body` | Subjects in the main body at the previous snapshot and not at this one, and how many were held on by, or named by, a belief retired since or that an event since names. `main_body_replaced` is true when another part became the largest, so the count is a swap, not departures |
| `structural_seconds`, `pass_seconds` | How long the graph computation and the whole pass took |

**Reading the island rate.** A subject's first placement is written once, the
first night it is in the graph, and never changed. A retirement, merge or
link you make later does not move the rate. Deleting a subject
(`particles subjects delete` or `subjects gc`) removes its row and names it
in the delete's event; the exported rate counts it back, so a `gc` does not
read as an improvement. A subject created before the pass first ran has no
row. The rate measures what extraction and subject resolution do with new
material: a rise above 40 % on two runs in a row means more new subjects
start out disconnected than in recent months, and is worth reading against
recent extraction changes. Whether your own retirements cut subjects off is
read from `left_main_body` instead.

**What is kept.** The snapshots are derived and can be dropped: the next run
writes a new one, and `left_main_body` returns once a second run has written
one. The first-placement record cannot be rebuilt, so it is kept by every
rebuild, `db init --force` included.

To turn the pass off, set `consolidation.stitch.enabled: false`; the run
record then carries no `graph` key.

### Finding a link for a stranded region

A stranded region is an island, or a part of the main body that one belief
alone holds on. The pass asks two questions of each one, largest first:

- **Is a stranded subject the same entity as a main-body subject?** Asked of
  a pair that shares a spelling, ignoring case and spacing. `external_ref_conflict`
  answers no when the two point at different external records (two Wikidata
  items, say); `alias_collision` answers yes when the shared name is
  identifier-like (it has a digit, one of `. / _ # :`, an internal capital,
  or two words with one capitalised) and is neither a bare file name such as
  `README.md` nor a common word.
- **Does a belief on the region name a main-body subject it does not link?**
  `verbatim_identifier` answers yes when the belief's text contains the
  subject's identifier-like name as a whole token.

Each check starts in **shadow**: its verdict is written to the probe ledger
and acts on nothing. A pair is asked again only when the check's version or
either side's text changes. Two model judges, one per question, run only on
what the cheap checks left open, and only when
`consolidation.stitch.max_judge_calls` is above 0 (off as shipped). A
judge's verdicts count only once its stamp is listed in
`consolidation.stitch.judge_admitted`.

**Labelling a check.** `particles labels sheet OUT.csv --rung RUNG` writes a
sheet of a check's newest yes verdicts (`--verdict no` for its no verdicts,
`--size` and `--seed` to draw another sample); fill the `label` column and
record it with the command the sheet prints, which reads
`particles labels record OUT.csv --question subject_identity` (or
`subject_mention`). `particles labels standings` reads each check against
its bar. A cheap check is admitted by a release that drops its shadow flag,
once its labels meet the bar; a judge, by listing its stamp.

**The card.** Once an admitted check says yes for a region, the pass raises
one `stranded_region` card for it, at most `consolidation.stitch.max_cards`
(50) new ones a night. The card lists the region's subjects and beliefs, the
belief that alone holds it on, and each candidate link under an id. Its
gestures:

- `particles curate apply merge-subjects KEY --members CANDIDATE` merges the
  stranded subject into the main-body subject an identity candidate names.
- `particles curate apply link-subject KEY --members CANDIDATE` adds the
  main-body subject to the belief a mention candidate names.
- `particles curate apply separate KEY` rules that the region's subjects
  stand apart. A permanent `dismiss` is the same ruling. The card returns
  only when a subject joins the region.

`particles curate stitch-undo EVENT` reverses a merge or a link, by the event
id the gesture printed. Over HTTP the gestures are
`POST /curation/stranded-region` and `POST /curation/stranded-region/undo`.

**The stake line.** A retire or merge card whose belief alone holds a region
on, with a stitch card open for that region, says so: how many subjects and
beliefs would be cut off, and the stitch card's key, so you can rejoin the
region first. It never changes the card's rank.

The run record's `graph.stitch` block counts the candidates, each check's
verdicts by region size, the cards built, the judge calls and the owner's
actions on stitch cards since the last snapshot.

## Delta scope

By default the semantic passes probe only the particles created or modified
since the watermark, plus particles from corpus entries deposited since then.
The watermark is the previous eligible run's **`started_at`** (not its
completion, so nothing written mid-cycle ever falls between two runs'
windows; overlap re-probes are idempotent), and the scope is computed *after*
pass 1 and the embed pass, so the particles extraction just minted are
censused in the same run. The beliefs the embed pass gave a vector join the
scope too, though they keep their original `asserted_at`.
Watermark-eligible means: a successful, non-degraded run by the consolidation
verb itself; a structural-only night or an interactive `particles audit`
never advances the watermark. Nightly cost therefore scales with the day's
delta, not the store. The first run (no prior eligible record) and
`--scope store` run store-wide, still capped, with the "probed X of Y
candidate pairs" disclosure. The below-cap tail of *pre-existing* pairs is
never reached by delta-scoped runs. Repeated `--scope store` runs do reach it,
because a pair already cleared is skipped without spending the cap, so each
run probes further down the similarity order. `particles lint` remains the
exhaustive instrument in one run.

The census's own window opens at the last census's `started_at`, not the
last run's, so a belief written on a night the census skipped is probed by
the next one.

## The census cadence

The census is the cycle's largest LLM cost and the only report-only pass: its
findings become curation cards, and nothing it finds changes what retrieval
returns. On the measured LongMemEval cycle (2026-09-20) it made 30,000 of the
cycle's 36,627 calls. It therefore runs every
`consolidation.census.interval_hours` (default 168, weekly) while every other
pass runs nightly. A run up to an hour early still counts as due, so a
scheduler's drift does not slip it a night.

A night that skips it says so in the report, in place of the counts:

```
  census skipped: last ran 2026-09-28 03:30 UTC, next due 2026-10-05 03:30 UTC (consolidation.census.interval_hours = 168)
  as of that census: 4 contradictions, 16 duplicate groups, 7 stale
```

The counts are the last census's, not that night's, and the run reports no
deltas. The next census reports its deltas against the last census. Between
censuses the curation queue is served from the last census's stored
collection, and `particles curate` does not mark it stale until it is a day
older than the interval.

- **The first run on a store runs the census**, as does any run when no census
  is on record.
- **`--scope store` runs it whatever the interval**: it is the deliberate
  whole-store census.
- **Only a full census counts.** A structural-only or key-less night that runs
  the census probes nothing, so it does not reset the interval, and an
  interactive `particles audit` does not either.
- **`consolidation.census.enabled: false`** never runs it from the cycle; the
  queue keeps serving whatever collection is stored.
- **`interval_hours: 0`** runs it on every cycle, the behaviour before the
  setting existed.

`particles audit` is unaffected: it runs its own census on first contact.

## Degradation: structural-only is disclosed, never silent

With no API key, an open circuit breaker, `--structural-only`, or
`consolidation.semantic: false`, the LLM-free passes (curation refresh,
projection render) still run in full; extraction and the probe-bearing
reconcile sweep are skipped (each disclosed), the census runs structural
finders + REPORT-mode duplicates only, and utility mining runs the literal
tier only. Every skip is disclosed in the report and recorded on the run
record (`semantic_degraded` + reason). A degraded run's contradiction line
reads **"not probed this run"**, never "0", and a degraded run never
advances the delta watermark, so everything it did not probe stays in scope
for the next full run.

## The run record

Each run writes one `CONSOLIDATION_RUN` operator event with a
versioned payload (`format: 1`): per-pass status/durations, per-pass LLM call
counts, the machine-readable census (probe counts, duplicate totals, pending
backlog, utility events), degradation disclosures, provider/model per
purpose, and `started_at` / `completed_at` (`started_at` is the next run's
delta watermark; see [Delta scope](#delta-scope)). "Is the cycle actually
running?" is one command:

```bash
particles events list --type CONSOLIDATION_RUN
```

`particles audit` records the same event shape (`actor: audit`) and the
report's headline lines carry "+2 since the last census" deltas against the
most recent prior run of either kind that ran a census, but an audit event
neither advances the
consolidation watermark nor satisfies `--if-due` (the audit runs none of the
cross-session passes, so it cannot stand in for a consolidation run).

## Concurrency and failure

- **One cycle at a time.** A `consolidate.lock` file in the integration state
  directory (`claude_code.state_dir`) serializes cycles. The running cycle
  holds a kernel advisory lock on it, so a cycle that is still
  running is never reclaimed, however long it takes, and a crashed cycle frees
  the lock the moment its process exits. A second caller starts nothing and
  exits 0 with a message naming the holder, for example
  `consolidation already running (pid 4242 on mbp.local, started 2026-09-29 10:30 UTC, pass extract since 10:31 UTC) — skipped`.
  Once the holder has run longer than `consolidation.lock_timeout_minutes`
  (default 120), the caller also writes
  `warning: consolidation lock held for 8h 19m; if it is hung, stop pid 4242`
  to stderr, still with exit 0. A hung cycle is never stopped for you: check
  the pid and stop it if it is not making progress. On a filesystem without
  advisory locks, and against a lock left by a pre-change version, the lock
  falls back to the old rule (a dead pid, or older than
  `lock_timeout_minutes`, is reclaimed). Upgrade every venv or image that runs
  cycles against one state directory at the same time.
- **A killed cycle is not retried at the pass that killed it.** A cycle that
  is killed (by the kernel for memory, by `SIGKILL`, by power loss) writes no
  run record, so the next scheduled run is still due. It finds the dead
  cycle's description in the lock file, which names the pass it died in, and
  leaves that pass out: the run record lists it as skipped with the reason
  `deferred: an earlier run was killed during this pass`, and the log carries
  a warning. The run then completes, and the following cycle tries the pass
  again. If the retry is killed in a later pass, both are left out. A run
  started by hand with `particles memory consolidate` tries every pass.
- **Interactive sessions interleave safely.** The lockfile serializes
  *cycles*, not writes: each pass takes the cross-process write lock
  per transaction exactly as its verb always has, and every pass is
  idempotent.
- **Failure mid-pass: continue and report.** A failing pass is caught,
  recorded on the run record (`failed(<error>)`), and the cycle continues;
  the zero-LLM projection render still runs, so a flaky network night never
  leaves `MEMORY.md` staler than it had to be.

## Configuration

```yaml
consolidation:
  min_interval_hours: 20    # --if-due threshold
  run_at: null              # set time of day, "HH:MM"; replaces the interval
  time_zone: UTC            # IANA zone run_at is read in
  extract_pending: true     # pass 1 on/off
  max_pending_entries: 20   # pass 1 per-run cap
  priority_tags: [rule-file, memory-file]  # pass 1 takes these entries first
  transcripts_newest_first: true  # transcripts newest session first
  stale_first: true         # edits of already-read sources before transcripts
  backlog_share: 0.1        # share held from transcripts for never-read sources; 0 = off
  extract_budget_usd: null  # pass 1 nightly US$ budget, filled in rounds
  extract_max_rounds: 6     # rounds a budgeted pass 1 may run
  extract_batch_wait_share: 0.5  # share of the batch-wait budget pass 1 may use
  extract_batching: true    # pass 1 pooled half-price batching
  semantic: true            # LLM passes on scheduled runs
  max_reconcile_probes: 50  # pass 2 per-run probe cap (highest-similarity-first)
  max_paraphrase_probes: 30 # paraphrases per-run update-probe cap
  embed:
    max_per_run: 500        # beliefs given a vector per run, oldest first; 0 = off
  lock_timeout_minutes: 120 # warn that a holder may be hung
  lock_heartbeat_seconds: 60        # holder heartbeat interval
  lock_heartbeat_stale_minutes: 10  # another host's holder is stopped after this
  contradiction_disclosure:
    enabled: true           # pass 3b on/off
    max_per_run: 10         # new records opened per run; the rest wait
  reanchor:
    enabled: true                     # pass 2c on/off
    max_retirements_per_run: 20       # update retirements examined per run
    max_candidates_per_retirement: 8  # claims sent in one probe call
    max_restatements_per_run: 20      # second readings, and so writes, per run
  batch_wait:
    budget_seconds: 3600        # total batch waiting per run
    min_remaining_seconds: 300  # below this, remaining sets run sequentially
  census:
    enabled: true               # pass 3 on/off from the cycle
    interval_hours: 168         # weekly; 0 = every run
```

Detection thresholds deliberately stay where they live (`audit.*`, `lint.*`,
`utility.mining.*`, `links_suggest.*`): consolidation composes the finders,
it does not re-tune them.

### Half-price probes: batch completion

Nobody is waiting for a 03:30 run, so its two largest probe populations, the
contradiction probe (capped at `audit.max_contradiction_probes`) and the
utility use judge (`utility.mining.max_behavioural_calls`), are
submitted to the Anthropic **Message Batches API** instead of one call each:
the contradiction probe as one job, and the matcher's requests for every
session the pass mines pooled into one more. All token usage in a batch is billed at **50%**. At today's caps
that is roughly 1200 of the cycle's ~1250 nightly probe calls.

The trade is latency for price: a batch usually completes within an hour and
may take up to 24, which is why only a caller that has declared itself
latency-tolerant takes it. `particles lint` and the first-run `particles audit`
always run the sequential per-probe loop and keep their answer-in-seconds, no
matter what is configured here.

```yaml
llm:
  batch:
    enabled: true                # false ⇒ everything sequential, as before 0218
    min_requests: 4              # below this, a batch is not worth the round trip
    max_requests_per_batch: 1000 # a larger set is chunked into successive batches
    poll_interval_seconds: 30    # how often processing_status is checked
    max_wait_seconds: 3600       # per-batch wall-clock ceiling
```

Failure behaviour is the existing probe-unavailable degradation, at three
levels. A batch the provider refuses outright falls back to sequential calls
(you lose the discount, not the pass). A batch still processing after
`max_wait_seconds` is cancelled and its probes report unavailable, so a stuck
job cannot hold the cycle open until the API's own 24-hour expiry. An individual
request that errored or expired inside an otherwise healthy batch comes back as
one unanswered probe, counted in the run's disclosure, never silently dropped.

One pass is **not** batched: the reconcile sweep (50 probes/night, whose loop
skips candidates already demoted earlier in the same loop). It is still billed
per call.

To turn the whole thing off and get a cycle that finishes fast at full price,
set `llm.batch.enabled: false`.

### Half-price extraction: the pooled extract pass

The extract pass is the cycle's dominant **token** consumer (the Claude Code
session harvests are large transcripts), and since it rides the same
Message Batches discount: the capped pending set runs as concurrent
per-snapshot tasks whose chunk requests merge into **one nightly batch job**
through a completion pool, so the whole set (single-chunk documents
included) clears `llm.batch.min_requests` together. Wall clock for the pass
becomes roughly one batch turnaround instead of 10–20 sequential multi-minute
calls.

What does *not* change: interactive `particles extract` and `reindex` stay
sequential; per-snapshot failure isolation is the existing machinery (an
unanswered request resets its snapshot to PENDING for the next night; an
account-level failure stops the pass with one disclosed error); and at most
one snapshot per corpus entry runs per night, so carry-forward keeps seeing
the previous snapshot's persisted chunk hashes. Vision-flagged PDF pages and
image sources are multimodal and still run sequentially at full price.

`consolidation.extract_batching: false` restores the serial per-snapshot loop
exactly; `llm.batch.enabled: false` keeps the pooling but degrades dispatch to
sequential full-price calls.

### A budget for the whole run's batch waiting

`llm.batch.max_wait_seconds` bounds one batch. A run submits several, one pass
after another (the extract batch, the census probes, then the utility matcher's batch),
and on a slow-batch night each can wait out its full ceiling.
On 2026-09-29 nine batches did, and the scheduled run was still going ten
hours after it started.

`consolidation.batch_wait.budget_seconds` bounds the sum. Each batch waits at
most the balance left, and once less than `min_remaining_seconds` remains, the
rest of the night's sets run as ordinary sequential calls at full price. The
extract batch comes first, so it always has the whole budget and keeps the
half-price path; what moves to full price on a slow night is the tail of the
census and utility work: short probes that, on the store this was measured on, bill under half a dollar a night at full price.
Nothing is skipped, and the results are the same either way.

A spent budget is disclosed in three places: a clause on each affected pass in
the run record, a `batch_wait` object in the `CONSOLIDATION_RUN` payload that
names the pass during which the budget ran out, and one line in the report:

```text
  batch-wait budget: waited 3512s of 3600s, spent during extract; 1 batch(es) cut short (12 request(s) unavailable), 2 set(s) sequential at full price (31 request(s)) (consolidation.batch_wait.budget_seconds)
```

A batch cut short by the budget reports its requests unavailable, as an
expiry at `max_wait_seconds` does: its snapshots return to PENDING and its
probes go unanswered this night. Such a night is not marked degraded. The
budget covers waiting only; sequential work and the zero-LLM passes are not
charged to it.

### A dollar budget per run, and a dry run first

`consolidation.budget_usd` (default `null`, unbounded) caps one run's spend in
US dollars at list price. Before each pass that calls a model, the cycle adds
the pass's estimate to what the run has spent so far; a pass that would cross
the budget is skipped and disclosed as `spent US$X of US$Y; pass N skipped`.
The census degrades to its structural finders and utility mining to its
literal tier instead of skipping, and passes that call no model always run.
Between Message Batches chunks, a chunk that would cross the budget is not
sent, and its requests come back unavailable. A run the budget limited does
not advance the delta watermark, so the next run probes what it skipped. The
run record carries a `budget` block naming the budget, the spend, and what was
skipped.

`particles memory consolidate --dry-run` runs each pass's gather only and
prices it: the snapshots pass 1 would extract, the pairs the sweeps and the
census would probe, and the utility work. It writes nothing, takes no lock and
calls no model. Pass 1 is planned as the extractor will read each snapshot: an
append-only transcript as the tail it added since its last extraction, with the
context shown before it, a chunk whose claims the store already holds as
carried forward, and nothing past `extraction.max_llm_calls_per_source`. Its
line says how many characters that is out of the whole. The figure is list
price over estimated tokens. `llm.batch_discount` applies to the calls that
would ride a batch (pass 1 and the use judge, when `llm.batch` would submit
them), the extraction prompt's cached prefix is priced at the model's cache-read
rate (`llm.cache_read_price_multiplier_by_model`), and a transcript's expected
output is scaled by `audit.estimate_output_scale_by_source_type`. Output still
leans high, so the figure is an upper bound: on one store it projected about
US$4.88 for a night whose comparable predecessors billed US$2.56 to US$3.81
(about US$17 before the dry run planned each read and priced batches).
`consolidation.budget_usd` decides with the same estimate of each pass. Compare
the dry run with the `LLM usage: … ≈ $X at list price.` line a metered run
prints. Without an API key the dry run treats every model pass as skipped and
prices nothing. What runs have actually cost is on the [cost page](../benchmarks/cost.md).

### When the backlog outgrows the cap

Pass 1 extracts at most `consolidation.max_pending_entries` corpus entries a
night. Every Claude Code session end deposits a new transcript snapshot and
every edited memory file a new generation, so on a busy week the backlog can
grow faster than the cap drains it. Nothing fails when that happens; new
material simply waits. The report line and the run record are where it shows:

```text
  pending          extracted 13, 2 left for retry (296 remain, oldest waiting since 2026-07-19; the next run continues)
```

Pass 1 reads four classes in order. Every
snapshot of one source is in the same class, and a source's own snapshots are
always read oldest first.

- **Rule and memory files go first.** Entries carrying a tag in
  `consolidation.priority_tags` (default `rule-file` and `memory-file`) take
  the cap's slots before anything else, so a file edited during the day is
  extracted that night, after the refresh pass has noticed the edit. The cap
  and the nightly spend are unchanged. Set the list to `[]` to drop the class.
- **Edits of sources the store has already read come next.** A changeable
  source (a vault note, a web page) that the store has read and that has
  changed since is where the store states what the source no longer says, so
  it is read before transcripts and before anything never read. After a
  budgeted first vault import, an edited note the import already read is
  therefore read the next night. Set `consolidation.stale_first: false` to
  return these to the last class.
- **Transcripts newest session first.** Among the transcripts, the session
  with the most recent pending snapshot is read first, so last night's work is
  recallable the next day, and each session's own snapshots are still read
  oldest first. Least-tried still comes before newest. Where a night reads
  fewer transcripts than arrive, the oldest ones wait, and `oldest waiting
  since` names them. Set `consolidation.transcripts_newest_first: false` to
  read transcripts with the last class, longest-waiting first.
- **Everything else last**, longest-waiting first: sources never read (a vault
  backlog, a deposited web page) and the rare already-read source whose new
  snapshot only adds text.

**The never-read sources are not starved.** While they wait, the transcripts
may not take the last `consolidation.backlog_share` (default 0.1) of the
night's slots and extraction budget, nor the last round a budgeted night can
start, so at least one never-read source is read each night. The first two
classes are never held back. A round reads one kind of source, so a backlog of
web pages and Reddit posts is read one kind a night. Set the share to `0` for
strict class order. The run report's pending line splits what was extracted
by class when more than one class had work.
- **An entry waits from its first unread edit.** A file edited five times
  between runs holds one pending snapshot, the newest (the other four are
  skipped as superseded). The queue orders that entry by when the first of
  those edits was captured, not by the newest one, so editing a file again
  does not send it to the back. `oldest waiting since` reads the same time,
  for the longest-waiting entry of any kind.

Four behaviours keep one bad snapshot from holding the queue:

- **Least-tried first.** Each snapshot counts how many times extraction has
  claimed it. A snapshot whose every LLM call failed (a reply cut at the
  output budget, a batch still running at `llm.batch.max_wait_seconds`) is
  handed back PENDING and waits behind every snapshot not yet tried, where
  before it was first in line again the next night.
- **The cap counts entries.** One snapshot per corpus entry runs per pooled
  night, and the cap is filled with distinct entries, so a transcript with six
  pending snapshots takes one slot rather than six.
- **Stranded claims are released.** A snapshot left IN_PROGRESS by a killed
  run for longer than `extraction.stale_in_progress_minutes` is returned to
  PENDING at the start of the pass.
- **Nothing is counted twice.** `extracted` counts only snapshots that reached
  COMPLETE. A snapshot handed back PENDING is reported as `left for retry`, and
  one that completed with no belief written, carried forward or matched is
  reported as `with no beliefs` (and listed by `particles lint` as
  `EMPTY_COMPLETE_SNAPSHOT`). The run record carries the same counts as
  `pending_extracted`, `pending_retry`, `pending_empty`, `pending_failed`,
  `pending_reset_stale` and `pending_oldest_at`.

### A nightly extraction budget

The cap is a count, and a snapshot's cost varies with its length. To spend a
fixed amount on extraction each night instead, set a dollar budget for pass 1
and raise the cap, which stays the per-run ceiling:

```yaml
consolidation:
  extract_budget_usd: 4.0
  max_pending_entries: 200
```

Pass 1 then reads in rounds, each one pooled batch at the batch price, until
the budget is spent:

- **Round 1 is priced at its worst case**: every planned call at
  `extraction.max_tokens` of output. Its planned output cannot carry the night
  past the budget, however wrong the estimate is.
- **Later rounds use measured cost.** After a round, pass 1 divides what that
  round actually spent by its estimate. The factor is kept for each kind of
  source (rule and memory files, transcripts, each other source type), from
  tonight's rounds only, and needs five snapshots of that kind. A round reads
  one kind and may take half of what is left, and its worst case may be at
  most twice what is left, so no night spends more than twice its budget
  through planned calls.
- **A snapshot that does not fit is skipped**, keeps its place, and may fit a
  later round. One whose worst case exceeds the whole budget is named on the
  report line; read it with `particles extract --snapshot-id`.
- **The run stops** when nothing fits, at `max_pending_entries` snapshots, at
  `consolidation.extract_max_rounds` rounds (default 6), or when pass 1 has
  used `consolidation.extract_batch_wait_share` (default half) of the run's
  batch-wait budget, so the passes after it keep the batch price.
- **A second check runs between batch chunks**: once measured spend reaches
  the budget, no further chunk is submitted.

The report line says what the budget did:

```text
  pending          extracted 84, … (519 remain, oldest waiting since 2026-07-19; the next run continues); extraction budget: 6 round(s), spent US$3.71 of US$4.00, estimate CONVERSATION ×0.25, stopped: rounds
```

The run record's `extract_budget` block carries the same figures, each
round's charge, estimate, worst case and measured spend, and `overshoot_usd`.
A budget is list price as the usage line meters it, not your account balance.
On an extraction model with no `llm.price_per_mtok` entry the budget cannot be
read in dollars, so pass 1 runs its unbudgeted count instead.
`particles config validate` and `particles hook doctor` warn about that, about
a budget not below `consolidation.budget_usd`, and about a ceiling still at
20. On a thin client (`engine.base_url` set) consolidation runs on the engine
with the engine's own config: set the budget and the ceiling there, and read
the doctor, whose `tuning:` line names each setting the two configs disagree
on and whose budget warnings are evaluated on the engine's config
([Remote engine](remote-engine.md)). `memory consolidate --dry-run` shows round 1 exactly and projects the rest
from the last run's factors.

A COMPLETE snapshot is not always an extracted one. The refresh pass records
an unchanged local file as a `REVISIT` snapshot with status COMPLETE, which
means "no fetch work is owed", even when the `RESPONSE` snapshot it points to
is still PENDING. To ask whether a source's content was extracted, read the
status of its `RESPONSE` snapshots.

**Catching up by hand.** When the backlog you care about is small and the rest
can wait, extract it directly. `--tag` scopes `--all-pending` to the corpus
entries that carry a tag, and the Claude Code harness tags every memory file
it harvests `memory-file`:

```bash
particles extract --all-pending --tag memory-file
```

This runs sequentially at full price (no batch discount), releases stranded
claims first, extracts only the newest generation of each edited file, and
exits 1 if any snapshot failed or was left PENDING. Price it before you run
it. `particles audit ~/.claude/projects/<key>/memory --estimate` prices every
file in the memory directory at the same per-call rates without depositing or
calling anything, which bounds this backfill from above.

### Local-model structured output

The cycle's JSON-shaped LLM calls (extraction, the contradiction probe, the
behavioural utility matcher) now pass their reply schemas through the
completion port. When a purpose is routed to a named OpenAI-compatible
provider (e.g. the compiled-in `local` entry), the entry's
`structured_output: auto` (the default) sends OpenAI-style
`response_format: {type: json_schema, strict: true}` so a local model cannot
silently drop particles behind unparseable JSON; an endpoint that rejects the
parameter gets one retry without it (a logged downgrade back to
tolerant-parser reliability). Set `structured_output: off` to disable. The
Anthropic provider ignores the schema in v1. Note: v1 ships the semantic
passes on the configured (Anthropic) provider; routing `semantic_lint` to a
local model is one config edit, pending the probe-quality measurement named
in the consolidation design.

## Scheduled credential profiles

`consolidation.credential_profile` names a macOS Keychain credential binding
for scheduled consolidation. The binding includes the store, extraction
provider and endpoint; changing any of them requires enrolment for the new
binding. The key itself never belongs in YAML or a job definition. Environment
credentials take precedence. Ordinary library, hook and MCP callers remain
environment-only; only explicit scheduled consolidation enables the fallback.
Missing or locked credentials must stop paid passes without a background
prompt. Runtime or interpreter changes can invalidate Keychain access, so
check the scheduled binding after an upgrade.
