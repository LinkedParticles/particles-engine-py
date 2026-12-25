# Refreshing mutable local sources

A file you deposit is frozen at deposit time. That is the right default for an
archived PDF, and the wrong one for a file you keep editing: a project's
`AGENTS.md`, a `CLAUDE.md`, an agent-memory note. Those get revised, and without
a refresh loop the store keeps asserting whatever the file said the day it was
deposited, at full confidence, long after the rule changed.

This page covers opting such a file in, tracking the whole set of
operating documents at once, what happens when one changes, and the
one-time cleanup for stores that predate the feature.

That conversation harvest is the
[Claude Code integration](../user-guide/claude-code.md), and this page is its
other half: harvest tells the store what happened in a session, rule-file
refresh tells it what the standing rules currently are.

Why bother: a store fed only by conversation harvest ends up holding claims
*about* your rules rather than the rules themselves. Measured on this project's
own store before, 34 ACTIVE particles mentioned the
never-prepend-`export PATH` rule, and not one of them stated it.

## What "refreshable" means

An entry is re-checked when **both** are true:

| Property | Value | Why |
|---|---|---|
| `fetch_policy` | `LAZY` | The gate. Local deposits default to `NEVER`, so nothing starts refreshing on upgrade; you opt in per source. |
| `mutability` | `MUTABLE` | The promise that content may change anywhere, so a new version *replaces* the previous one rather than adding to it. |

Both are promises you make about the source; the SDK does not guess them.

## Opting a rule file in

```bash
particles deposit ./AGENTS.md --mutability MUTABLE --fetch-policy LAZY
```

```
entry_id:    bb6910e9-856c-4bc5-9de0-1e9f7ad19d48
snapshot_id: cdcf456c-21d3-46a5-a897-b32b9d664fd4
```

Both flags are **local-file only**. A URL deposit takes its class from the
importer that handles it, and a deposit against a remote engine uploads the
bytes rather than the path (the engine has no file to re-read later), so both
cases refuse the flags rather than silently ignoring them. For the same reason
the engine's `POST /corpus/deposit/text` refuses `fetch_policy: LAZY` with a
`400` unless `uri_r` is an `http` or `https` URL. A `file://` URI-R sent over
HTTP names a file on the caller's machine, and a refresh would read whatever
sits at that path on the engine's machine instead.

## Tracking the whole set at once

Depositing rule files one flag-pair at a time gets tedious, and the point of
having them in the store is that *all* of them are there. `particles rules`
treats the operating documents as a set:

```bash
particles rules
```

```
rule_sources.paths is empty — discovered roots: /path/to/proj, /Users/you/.claude
  —         not tracked                       /path/to/proj/AGENTS.md
  —         not tracked                       /path/to/proj/docs/AGENTS.md

2 rule source(s): 0 tracked, 0 enrolled in the refresh loop (fetch_policy=LAZY),
0 exempt from the document-meta exclusion.
Run `particles rules sync` to track the rest.

No refresh root recorded yet.
```

With `rule_sources.paths` empty the set is **discovered**: the nearest ancestor
of the working directory containing a `.git` entry, plus `~/.claude`. Setting
`paths` turns discovery off and the list is taken literally. Either way the
resolved set is printed before anything is written.

```bash
particles rules sync
```

```
  registered  /path/to/proj/AGENTS.md
  registered  /path/to/proj/docs/AGENTS.md

2 rule source(s): 2 new/changed, 0 unchanged, 0 failed.
Run `particles extract --all-pending` to turn the new snapshots into beliefs.
```

A sync also records each root it resolved. The refresh reads rule files only
under a recorded root (and `rule_sources.paths`, the main checkout of a
recorded worktree, and `~/.claude`), never under the directory it happens to
run from, so the nightly run admits the same files wherever it starts and a
cloned repository's rule files are never read. `particles rules`
lists the recorded roots, marks one that no longer exists as missing, and
counts the enrolled sources the refresh refuses, one line per cause with the
fix for it; `particles hook doctor` prints the same lines, and the nightly
run's summary gives the total. A source **outside every allowed root** is fixed
by a root: after the upgrade that introduced recorded roots, run
`particles rules sync` once from each project whose rule files you track, since
until then those files are reported and not refreshed. A source **enrolled by a
depositor the local refresh does not trust** (see the knobs below) is not fixed
by a sync, because an entry keeps the depositor that first created it; if the
files are yours, add their directory to `local_refresh.allowed_roots`.

A recorded root counts only while you own its directory, and a rule file read
through one (or through the main checkout of a recorded worktree) must be yours
too, judged on the open file. Whether a file must
be yours is decided from the path of the file that was opened, not from the
name looked up before the open, so a directory swapped between the two cannot
skip the check. This keeps another user on a shared machine from replacing a
recorded directory, or writing into one, to put their rule files into your
store. `particles rules` marks a recorded root another user owns, and the
sources under it are counted as **under a recorded root another user owns**.
If you trust that directory (a shared team checkout, for example), add it to
`local_refresh.allowed_roots`, which these checks do not cover; otherwise
remove the row with `particles rules forget`. A rule file another user wrote
under a root you own is refused at the read and logged with its owner, and
`particles rules`, `particles hook doctor` and
`particles rules forget` count it as refused, as they count a hard-linked
file, rather than as refreshed. `rules sync` does not record a directory
another user owns.

One check decides every one of these questions: a
store, its SQLite sidecars, the config file and a rule file under a recorded
root are trusted only when you own the file, no other user may write it, and
no user but you and root may change a directory its name resolves through,
including a directory a symbolic link on the way sits in. A config file other
users may write, or one in a directory they may write into, stops the refresh
as a store others may write does: `particles corpus refresh` exits naming the
file, the nightly run records `refresh_skipped: config_writable_by_others`,
and `particles rules` and `particles hook doctor` count the sources it holds
back, with `chmod go-w`, or moving the file to a directory only you may write,
as the fix.

### Why the tag matters beyond addressability

The `rule-file` tag each entry carries is also what lifts the
document-meta exclusion for that source. Without it, a rules
document's *prescriptions* ("commits must be made with `uv run git commit -s`")
are liable to be classified `DOCUMENT_META` and kept off the default query
and projection surfaces, which delivers the descriptive half of a rules
document and silently drops the imperative half.

`rules sync` re-applies that exemption to particles a previous extraction
already wrote, because the stamp is a deterministic function of the entry's
tags rather than a re-classification:

```bash
particles rules sync --restamp-only
```

```
  scope exemption applied to 178 particle(s) across 23 entry(ies)

--restamp-only: 23 rule source(s) checked, 178 particle(s) restamped.
```

It is idempotent (a second run reports 0) and it never touches
`confidence`. See
[Troubleshooting → My `AGENTS.md` rules were extracted but never show
up](troubleshooting.md#my-agentsmd-rules-were-extracted-but-never-show-up).


Each file lands `LOCAL_MARKDOWN` / `MUTABLE` / `LAZY` and tagged `rule-file`, so
it is in the refresh loop from the first sweep:

```
  4022d333  lazy  · 1 snap · 2026-07-24       /path/to/proj/AGENTS.md
  e337ac1b  lazy  · 1 snap · 2026-07-24       /path/to/proj/docs/AGENTS.md

2 rule source(s): 2 tracked, 2 enrolled in the refresh loop (fetch_policy=LAZY).
```

Re-running is a no-op: identity is the `file://` path, so unchanged content
writes nothing. `--dry-run` resolves and prints without touching the store, and
`particles rules sync <path>…` overrides the configured set for one run.

`particles init claude-code` runs this step for you on install; a failure there
is reported and never fails the install.

Knobs, all under `rule_sources` in `config.yaml`:

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `true` | Rule-source tracking on/off |
| `paths` | `[]` | Registered files/directories; empty ⇒ discover |
| `filenames` | `AGENTS.md`, `CLAUDE.md` | Basenames collected when walking a directory |
| `max_depth` | `4` | Walk depth relative to each root |
| `max_files` | `200` | Cap per resolution; truncation is always reported |
| `exclude_dirs` | `.git`, `.venv`, `node_modules`, `worktrees`, … | Directory names skipped at any level |

!!! note "`worktrees` is excluded on purpose"
    An agent worktree is a full checkout carrying its own copy of every rule
    document. Registering those would track transient files that vanish with the
    worktree, and whose content is either identical to the canonical file or an
    uncommitted branch draft. The canonical checkout is the source.

### A rule file that carries a projected region

If a rule file self-hosts a projected region (the pattern: sentinels
that the store re-renders into), it is deposited with that region stripped: the
corpus must never archive the store's own output. Its snapshot bytes therefore
differ from the file's bytes, and the refresh ladder above compares exactly
those. Such a file is tracked but held out of the loop, and the report says so:

```
  4022d333  lazy  · 3 snap · 2026-07-24       /path/to/proj/AGENTS.md
  75b602d0  never · 1 snap · 2026-07-24       /path/to/proj/CLAUDE.md

3 rule source(s): 3 tracked, 2 enrolled in the refresh loop (fetch_policy=LAZY).
1 file(s) carry a projected region, so their deposited body differs from their
bytes; re-run `particles rules sync` to refresh those.
```

Keep those current with `particles rules sync`, which applies the same strip.
The rule generalises: a source whose deposit transforms the bytes cannot be
refreshed by a mechanism that compares them.

## Checking for changes

```bash
particles corpus refresh
```

With nothing edited:

```
Checked 1 local source(s): 0 changed, 1 unchanged, 0 missing.
```

After editing the file:

```
  bb6910e9  changed → snapshot 967909e0 PENDING

Checked 1 local source(s): 1 changed, 0 unchanged, 0 missing.
Run `particles extract --all-pending` to turn the new snapshots into beliefs.
```

The check is a two-step ladder, so a sweep over a large vault stays cheap:

1. **`stat` the file.** If its mtime equals the one recorded on the latest
   snapshot, nothing is read and no row is written. This is the common case and
   costs about a microsecond per entry.
2. **Hash the bytes.** Only reached when the mtime moved. A matching SHA-256
   writes a zero-byte `REVISIT` snapshot ("as of now, still the same content");
   a differing one writes a `RESPONSE` snapshot marked `PENDING`.

There is no network involved: no DNS, no redirects, no SSRF surface.

Only this host's files are checked. Each `file://` entry records the machine
whose disk its path names, and an entry another machine deposited (a client
whose hooks write to this engine) is never read here, even when the same path
exists on this machine: `corpus refresh` counts those entries and leaves them to
the machine that owns them. See
[Remote engine → Files on the client stay the client's](remote-engine.md#files-on-the-client-stay-the-clients).

!!! note "An unchanged mtime is a heuristic, not proof"
    Every ordinary editor, `git` operation, and formatter moves a file's mtime,
    and the comparison treats *any* difference (including one that moves
    backwards, as a backup restore can) as "re-read". A tool that
    deliberately preserves mtime while changing content (`touch -r`), however,
    will be missed. `particles corpus refresh --force` skips both the mtime
    check and the per-source-type re-fetch floor, and is the escape hatch for
    that case.

## What happens to the old beliefs

Extraction is what closes the loop:

```bash
particles extract --all-pending
```

```
Extracting 2 pending snapshot(s)…
  bb6910e9…/cdcf456c…  2 particles
  bb6910e9…/967909e0…  4 particles
```

Once the new snapshot is extracted, the beliefs still anchored to the snapshot
it replaced are demoted `ACTIVE → PROVENANCE_STALE`. For a rule file whose
guidance was corrected, that looks like this:

```
1dd8fa39  ACTIVE            snap 967909e0  Using `uv run git commit` puts `.venv/bin` on PATH…
4f19fff3  ACTIVE            snap 967909e0  One should never prepend `PATH="$PWD/.venv/bin:$PATH"`…
b1869fab  ACTIVE            snap 967909e0  The prescribed method for committing is `uv run git commit`.
fede4139  ACTIVE            snap 967909e0  Prepending `PATH="$PWD/.venv/bin:$PATH"` trips a shell-safety check.
57bfccb5  PROVENANCE_STALE  snap cdcf456c  Prefixing commands with `PATH=…` ensures that pre-commit is found.
d8fa22ef  PROVENANCE_STALE  snap cdcf456c  The pre-commit tool is located within the `.venv/bin` directory…
```

Two properties of that demotion are worth knowing:

- **It keys on document generation, not on meaning.** The lint's contradiction
  probe cannot do this job: a rule that was simply *deleted* produces nothing to
  contradict it, and "prefixing PATH works" and "prefixing PATH is forbidden"
  are both true and not logically inconsistent; only the document version says
  which one is operative. Because it needs no semantic judgement, the demotion
  costs no LLM calls.
- **It runs after extraction, not before.** A paragraph you did not touch keeps
  its particle via chunk-hash carry-forward, so an edit to one section does not
  re-pay for the rest of the file.

`PROVENANCE_STALE` is a demotion, not a delete: content, provenance, and
confidence are intact, the particles drop out of query results and the
projection, and they surface in `particles curate` if you want to look at them.

### A reworded sentence keeps its belief

A short file is read whole on every change, and the model does not repeat
itself word for word: a sentence you never touched can come back as a
paraphrase. Without a check, the demotion above would retire the old belief and
the new version would mint a reworded copy, and the old belief's review, trust
and history would stay behind on the retired copy.

Before the demotion runs, each new claim is paired with the nearest belief the
previous version alone stated, and the pass asks whether the two are one claim.
Two readings answer:

- **The same sentence**, ignoring quotation marks, dashes and other typography:
  the old belief is kept at once.
- **A model judgement** for a paraphrase. The old belief is kept only when the
  judge says it is the same claim, a separate reading finds that its value did
  not change, and the contradiction check finds no conflict.

A kept belief gains the new version as a source and keeps its first wording.
`particles particle show` prints the file's current wording under it as
"Restated as". The `extract` summary counts these as restated claims carried
forward.

When the judge reads a pair as two different claims and two update readings
find that the new one gives the old one's value a new value, the old belief is
retired as an update instead, and the new belief records which one it replaced.

The model judgement is in an admission period at first: its answers are
recorded and counted (`RESTATEMENT_SHADOW` in the quality notes), and nothing is
kept on its word until you turn it on. The settings live under
`generation.restatement` in `config.yaml`:

| Setting | Default | Effect |
|---|---|---|
| `enabled` | `true` | The whole check. `false` restores the old behaviour. |
| `judge_admitted` | `false` | Whether the judge's verdict keeps a belief. Turn it on once its labelled answers meet the bar below. |
| `floor` | `0.70` | How close (cosine) a pair must be to be asked. |
| `max_judged` | `64` | Pairs put to the judge per extraction; the rest are reported as `RESTATEMENT_UNASKED`. |
| `lineage` | `true` | Whether a changed value is recorded as an update of the old belief. |

To decide when to turn the judge on, print its recorded verdicts with both
texts and label each row `same`, `changed` or `different`:

```bash
python -m particles.operations.restatement_sheet > restatements.tsv
python -m particles.operations.restatement_sheet --summary restatements.tsv
```

The summary prints the lower bound of a 95 % confidence interval on the judge's
precision. Turn `judge_admitted` on when at least 100 labelled rows give a bound
of 0.95 or more. The sheet holds text from your files, so keep it outside any
repository.

Each judged pair costs one short model call plus one update reading. The
judge's verdict is remembered, so the same pair is not judged again on the next
extraction.

### A fact the re-reading left out

A re-reading of an edited note does not return every fact the note states. A
fact the reader skips has no new claim to be compared with, so the belief
that held it would be retired although the note still says it. Before that
happens, each such belief is looked for in the note's new text by a fixed
rule, with no model call: every code span, number and identifier the belief
names must appear together in one passage, with most of the belief's words
around them. A belief that names nothing of that kind is not judged, and is
retired as before.

The rule is in an admission period at first. Its findings are recorded and
counted (`STILL_STATED_SHADOW` in the quality notes), and every belief is
retired as before until you admit it. The settings live under
`generation.still_stated` in `config.yaml`:

| Setting | Default | Effect |
|---|---|---|
| `enabled` | `true` | The whole check. `false` asks nothing and records nothing. |
| `admitted` | `[]` | The rule versions whose finding keeps a belief, such as `still_stated@1`. Empty keeps the rule in its admission period. |

To decide when to admit the rule, draw a sheet of its findings, label each row
`yes` or `no` from the top (a row you cannot decide from the passage shown is a
`no`), and record it:

```bash
particles labels sheet still-stated.csv --rung still_stated --size 100 --seed 1
particles labels record still-stated.csv --question stated --subject still_stated@1 --audits stated --bar write@1
particles labels standings
```

The standings line reads admit, keep watching or rejected. With no wrong
label, 87 correct labels in a row admit the rule; each wrong label costs 39
more. The sheet holds text from your files, so keep it outside any
repository.

Once admitted, a kept belief records the new version of the note as a source
(`STILL_STATED` in the quality notes), `particles particle show` says which
version states it and which rule found it, and each extraction that keeps a
belief writes one `CLAIMS_CARRIED` event naming them. A kept belief is looked
for again at every later version of the note, and is retired at the first one
whose text no longer passes the rule. The rule cannot see a change that leaves
every code span, number and identifier in place, such as an added "no longer".
If a kept belief is wrong, retract it with `particles particle retract`.

### Only the newest pending version is extracted

Deposits are free and extraction runs when you choose, so a file edited five
times since the last pass has five pending snapshots. Four of them describe a
file that no longer exists: everything they would produce is demoted the moment
the fifth is extracted. The bulk paths therefore extract only the newest, and
say so:

```
Skipped 4 superseded snapshot(s) across 1 MUTABLE entry: a newer snapshot of the same source replaces them.
Extracting 1 pending snapshot(s)…
```

This applies to `particles extract --all-pending`, `particles memory
consolidate`, `particles reindex` (when it retries pending and failed snapshots)
and `particles audit`. On the project's own store it removed about one
extraction call in six from a backlog, and it means an edited file's beliefs
are current after one pass, where the nightly cycle used to work through the
old versions one per night.

What to know about it:

- **`MUTABLE` sources only, with one exception.** An `APPEND_ONLY` source (a
  session transcript, the archive file) and a `STABLE` one are always
  extracted snapshot by snapshot: their older snapshots are history, not
  superseded drafts. An `APPEND_ONLY` snapshot costs only the text it adds,
  since extraction reads it as a delta from the one before it (see
  [Reindex → Append-only sources](lint-and-review.md#append-only-sources)).
  The exception is an `APPEND_ONLY` snapshot that failed because its stored
  text is gone from disk. No retry can read it, and a later snapshot of the
  same source that was read holds its text, so it is marked as covered by
  that read and stops counting as a failed extraction. Restoring the stored
  text and naming the snapshot with `particles extract <entry> --snapshot-id
  <id>` reads it again.
- **A skipped snapshot is marked, not deleted.** It is recorded as `COMPLETE`
  with the id of the snapshot that replaced it, and its content stays in the
  corpus. To extract an intermediate version on purpose, name it and confirm:
  `particles extract <entry> --snapshot-id <id> --force` (see the next
  section for what that does).
- **A newer snapshot only counts if it can be extracted.** One that failed, or
  whose blob is missing from disk, never causes an older one to be skipped.
- **To extract every version**, set `extraction.collapse_superseded_pending:
  false`. Each intermediate version is then extracted, at one LLM call apiece,
  and kept as `PROVENANCE_STALE` history.

To see what a backlog will cost before you pay for it, with and without this
behaviour, run the read-only replay:

```bash
uv run python scripts/measure_pending_backlog.py
```

It makes no LLM calls and writes nothing.

### Extracting an older version never replaces the current one

Which version of a file is current is decided by when each version was
captured, never by the order the versions are extracted in. Extracting an
older version after a newer one leaves the newer version's beliefs ACTIVE: the
older version's beliefs that the current one does not state are retired again
in the same pass (`PROVENANCE_STALE`), and a belief both versions state keeps
its single ACTIVE copy. The `extract` summary carries a `LATE_GENERATION`
quality note with the count when this happens.

Two commands steer you away from it:

- `particles extract <entry> --snapshot-id <id>` refuses a snapshot older than
  the file's current version unless you pass `--force`. Extracting it pays the
  model for beliefs that are then retired.
- `particles reindex` with `--extractor-version`, `--extractor-id`,
  `--provider-model` or the stale-schema scope selects snapshots through the
  beliefs that match, and a belief carried forward from an earlier version
  still names the snapshot it was first extracted from. For a mutable file,
  `reindex` re-extracts the current version instead of that older snapshot.
  The plan line counts them (`N older snapshot(s) replaced by their entry's
  current version`). A belief that names only the older snapshot is picked up
  again by the next `reindex` over the same version, so a second run finishes
  moving it to the new extractor.

## Running it unattended

The scheduled consolidation cycle runs the same sweep as its first pass, ahead
of extraction, so an edit made today is re-snapshotted, extracted, reconciled,
and reflected in `MEMORY.md` in a single nightly run. See
[Scheduled consolidation](scheduled-consolidation.md) for the launchd/cron
recipe; nothing extra is needed to enable the refresh.

It appears in the run report as:

```
  local sources    12 checked, 1 changed → re-extracting
```

Unlike the LLM-priced passes, this one makes no model calls, so it still runs on
a `--structural-only` night: a run with no API key will not extract, but it will
still notice that the rules moved.

Knobs, all under `local_refresh` in `config.yaml`:

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `true` | The consolidation pass on/off |
| `max_entries` | `200` | Per-run cap, oldest-entry-first |
| `follow_symlinks` | `false` | Whether a path that has since become a symlink is followed |
| `allowed_roots` | `[]` | Directories whose files are refreshed whoever enrolled them |

Under the rule-file roots and `~/.claude/projects`, an entry is refreshed only
when a local command enrolled it: `rules sync`, `init claude-code`, the
SessionEnd harvest or `particles deposit`. Under `~/.claude/projects` the
memory files `particles audit` first deposited are refreshed too, once the
SessionEnd harvest has enrolled them. An entry an HTTP caller enrolled since
`1.210.4` is not refreshed in either place (SECURITY.md names the case of one
enrolled earlier); `local_refresh.allowed_roots` admits any entry under
the directories it names. Every refresh reads the file through
one descriptor and checks where that descriptor points, so a folder swapped for
a symlink after the root check is not followed. A file larger than
`local_files.max_bytes` (default 256 MiB) is skipped like an unreadable one;
the same cap applies to `particles deposit FILE` and the folder importers.

## One-time cleanup for existing stores

The demotion above only fires on snapshots extracted from now on. A store that
has been running for a while (in particular one using the Claude Code session
hooks, which have always re-deposited memory files as `MUTABLE`) carries a
backlog of beliefs from document versions that were superseded long ago and were
never retired.

Preview and apply it with:

```bash
particles corpus refresh --backfill-cascade
```

```
MUTABLE entries with more than one snapshot: 1
2 ACTIVE particle(s) across 1 entry are anchored to a superseded snapshot:
       2  …/project/AGENTS.md

They will be demoted ACTIVE → PROVENANCE_STALE. This is a demotion, not a
delete: content, provenance and confidence are kept, the particles surface in
`particles curate`, and the change is reversible.
Demote 2 particle(s)? [y/N]:
```

Answering `n` changes nothing. `--yes` skips the prompt for scripted use. The
command is idempotent; a second run reports `No particles are anchored to a
superseded snapshot. Nothing to do.`

Two things to expect before you run it:

- **The count can be large.** On the project's own dogfood store this was 3,127
  particles, about one ACTIVE belief in six. That is the accumulated backlog,
  not a bug in the count.
- **Your projection will change.** Those beliefs were ranking and being
  rendered; retiring them is the point, but re-render and skim the diff rather
  than running it unattended the first time.

An entry whose newest snapshot has not been extracted yet is skipped: retiring
the old generation before the replacement exists would leave the store with
neither. Extract first, then backfill.

## Deleted files

If a deposited file has moved or been deleted, the refresh reports it as
`missing` and does nothing else; the beliefs stay ACTIVE. This is deliberate:
"the file is gone" is not "the claims are false", and a `stat` taken during a
`git` operation is not evidence of a deletion. Retire those deliberately with
`particles corpus retract`, or re-deposit the file at its new path.
