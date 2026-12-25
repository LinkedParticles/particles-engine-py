# Claude Code memory

One command wires a Particles store into [Claude Code](https://code.claude.com)
as managed agent memory: a **small, ranked digest** of standing
context is pushed into every session's context window at session start (the
top beliefs by effective confidence, bounded to a few thousand tokens, never
the whole store), and everything a session produced is **harvested** into the
corpus at session end. No agent cooperation required.
The agent is stateless compute; the store is managed storage; the integration
moves data between them on lifecycle events the agent does not control.

If you want the store exposed as tools an agent calls instead, the two other
routes are the native MCP server
([Querying → MCP server](querying.md#mcp-server)) and the
[reference memory-server swap](memory-server-swap.md).

**Not using Claude Code?** The MCP server is harness-agnostic: Codex, Cursor,
Windsurf, Zed, OpenCode and Claude Desktop all read a store today, and the
digest can be projected into the instructions file any of them already loads.
[Connecting your coding agent](coding-agents.md) has a config block per harness
and an honest table of which capabilities each one gets.

## What this buys you

A memory file accumulates lines; the store accumulates *claims*, and the
difference shows up exactly where file memory hurts:

- **Rules born from incidents keep their provenance.** "Commit, push, and
  deploy are three separate go-aheads" is a typical agent memory: a rule
  decreed after something went wrong once. As a particle it carries *when* it
  was asserted and *which session* it came from, so a future session asking
  "does this still apply, and what was it protecting against?" is one hop
  from the answer instead of archaeology. If a later session writes
  "push automatically after each commit," that isn't a silent second line in
  a file; it's a detected contradiction, queued for your ruling.
- **Flaky-infrastructure facts age honestly.** "Sometimes the tailscale link
  between the two servers gets stuck in a slow mode" is true the day it's
  written and misleading the month after it's fixed. In a file it lives
  forever; here its effective confidence decays with age, `lint` flags it
  stale, and the fix *supersedes* it: the old claim retired with a pointer
  to what replaced it, not erased.
- **What you said about your old home stops describing your new one.** Tell
  a session "Sandeep's Curry House is a ten-minute walk from my flat", later
  say "I moved to Mumbai", and the store retires the old address. The nightly
  consolidation then rewrites the walking-distance claim as history: "was a
  ten-minute walk from the flat in Lajpat Nagar, Delhi, where the user lived,
  as of 2026-09-04". The restaurant stays in memory with its place, and it is
  no longer offered as around the corner. A claim the cycle cannot restate
  safely is left as it is and shows up in `particles curate` for you to
  decide.
- **The store can audit what your files can't.** The first run reads the
  memory you already have and reports what's lurking in it (contradictions,
  likely duplicates, probably-stale facts, cited-but-never-captured
  sources); see [The memory audit](#the-memory-audit). Those are questions a
  directory of markdown cannot answer about itself.

## Install

```bash
particles init claude-code
```

**Before you run it:** by default this gives *every* Claude Code project on
the machine one shared memory, and the first-run audit reads all of them. See
[One store serves every project](#one-store-serves-every-project) for what
that means and how to narrow it.

That one command:

1. **Merges two hook entries** into `~/.claude/settings.json`: a
   `SessionStart` hook running `particles hook session-start --store <handle>`
   and a `SessionEnd` hook that hands the session to `particles hook
   session-end-worker --store <handle>` (below), both with absolute paths so
   they work regardless of shell PATH. The merge is **marker-owned**: your
   existing settings and hooks are preserved byte-for-byte semantically;
   re-running `init` replaces exactly the Particles-owned entries
   (repair/upgrade); an unparseable settings file is an error, never a
   rewrite.
2. **Selects the memory store.** If `mcp.write.enabled_stores` names exactly
   one store, that's the one. Several → pass `--store <handle>`. **None (fresh
   install) → `init` creates and enables a `memory` store**: it initialises
   the store database (default `~/.particles/memory.db`) and appends
   `storage.stores.memory` + `mcp.write.enabled_stores` to your config file
   under the same never-clobber discipline (parse, preserve everything else,
   comments included, append, verify).
   **Pins the config file.** Every hook command and the MCP server
   registration carry an absolute `PARTICLES_CONFIG`, so each states its
   config instead of depending on where a session starts. The file
   is `--config <path>` if you pass it, else `PARTICLES_CONFIG`, else
   `~/.particles/config.yaml`, which `init` creates (a comment header, plus
   the `memory` store entries when it creates that store) if it is missing.
   A `config.yaml` in the working directory is never pinned unless you name
   it with `--config`. An existing MCP registration with no pin gains one; a
   registration pinned to a different file is left alone and reported, and
   `--config` replaces it. The MCP read tools read the `default` store, so
   when the pinned config names no absolute `storage.database_url` the
   registration also pins `DATABASE_URL` to the installed store; without it
   the server would open `./particles.db` in whatever directory a session
   starts in. A registration pinned to the same config gains that pin on a
   re-run unless it already carries a `DATABASE_URL`, which is kept as it is.
   A server started with a config pin refuses a store its config resolves
   against its working directory; a `DATABASE_URL` in its environment is used
   as given, so write one absolute. The registration also pins
   `PARTICLES_ENGINE_BASE_URL` empty. The registration carries these pins
   only since `1.221.7`, and a re-run from an earlier release could remove it.
   If yours is gone, run
   `particles init claude-code` again.
3. **Provisions the state directory** `~/.particles/claude-code/` (the hook
   log, the projection manifest `memory.yaml`, and under
   `projects/<project>/` each project's render snapshot, one-deep
   `MEMORY.md.pre-render` backup, and fold archive live there),
   writes the default `memory.yaml` when absent, and **seeds the projected
   region** into any existing `~/.claude/projects/*/memory/MEMORY.md` (an
   empty sentinel pair at the top of the file; all your content is preserved
   below it; see § The MEMORY.md projection).
4. **Installs the agent-onboarding skill files** into
   `~/.claude/skills/particles/`: three short Markdown files telling the agent
   which write verb to reach for, how to read effective confidence and the
   contested marker, and that ruling on a contradiction is *your* call, not
   its. Skip with `--no-skills`; manage them separately with
   `particles skills install` / `particles skills list`.
5. **Runs the first-run memory audit** over your existing
   `~/.claude/projects/*/memory/` directories: harvest → extract → one census
   report of what your agent's memory already contains (potential
   contradictions, likely-duplicate beliefs, probably-stale facts), with the
   cost estimate printed and confirmed first (see § The memory audit). Skip
   with `--no-audit`; a declined estimate or missing `ANTHROPIC_API_KEY`
   never fails the install.

Options: `--project` installs into the current repo's
`.claude/settings.local.json` (the *gitignored* local file, never the
committed `.claude/settings.json`, because the entries embed your store choice
and executable path); it changes only *where the hooks are installed*, not
what steps 3 and 5 read (see
[One store serves every project](#one-store-serves-every-project)) ·
`--dry-run` prints every file it would write ·
`--command <path>` overrides the hook executable for non-standard installs ·
`--config <path>` names the config file to pin ·
`--json` prints a machine-readable result instead of prose.

### Running from a source checkout

If you develop Particles and also use it as your own agent's memory, do not
point the hooks or the MCP server at the checkout you work in. Each Claude Code
session starts one `particles mcp serve` process and keeps it for the life of
the session. The server imports some modules only when a tool is first called,
so pulling new code under a running server mixes old and new modules, and a
tool call fails with an `ImportError`.

Run them from a separate, pinned copy instead, such as a detached worktree at a
release tag with its own environment:

```bash
git worktree add --detach ../particles-runtime v1.180.0
uv sync --project ../particles-runtime --frozen --no-dev
```

Then run `particles init claude-code` with that copy's
`../particles-runtime/.venv/bin/particles`, which bakes its absolute path into
the hooks, and register the MCP server with the same executable. To take a
newer release, check the pinned worktree out at the new tag, run the same
`uv sync`, run `particles db init` with the pinned executable and the hooks'
environment if the release ships a migration, and reopen your sessions.
Nothing else migrates the store: the hooks, the MCP server and scheduled
consolidation open it as they find it. The hooks and the MCP registration name
the path, not the version, so neither needs editing. Keep the pin current when
your working checkout shares a store with it: a newer checkout can migrate the
store's schema past what the pinned copy knows.

`particles hook doctor` reports all of this on its `install:` and `schema:`
lines. Run it with the same executable and environment the hooks use. It names
the install the hooks and the MCP server run and warns when the two differ,
when that install is a working checkout on a branch, or when it is pinned to a
tag older than the newest one the checkout has fetched, in which case it prints
the commands to advance it. It reads local tags only, so fetch first. Its
`schema:` line compares the store's migration with the running install's, both
ways. A store migrated by a newer release is a warning. A store behind the
running install fails the doctor, because whatever reads a column the pending
migration adds fails on it, and the line prints the `db init` command that
catches the store up. `particles memory consolidate` refuses to start on such a
store, with the same command, before it spends on any pass.

### Letting the agent install it

`--json` exists so an agent can run the installer itself and *report* the
outcome rather than you reading over its shoulder:

```bash
particles init claude-code --json
```

stdout carries only the result object: the store, the scope, what was created,
the installed hook commands, and a `next_steps` list of what is left for you.
Because it is non-interactive it implies `--no-audit`, and names the standalone
`particles audit` under `next_steps` rather than skipping it silently.

This is deliberately the **local** half of self-onboarding. The agent mints no
credential and grants itself nothing: the write allowlist
(`mcp.write.enabled_stores`) is untouched, and everything it writes still lands
at agent trust, below yours. A network-exposed MCP write transport would need
its own auth model, which is a separate decision that has not been made.

## One store serves every project

`particles init claude-code` gives every Claude Code project on this machine
the same store. The hooks go into your user-level settings, so they fire in
every project, and they all name one store:

- **The first-run audit reads every project.** It harvests every
  `~/.claude/projects/*/memory/` directory into that one store, not only the
  project you ran `init` from.
- **The harvest follows you.** Each session end deposits that session's
  transcript and that project's memory files into the same store, whichever
  project the session was in.
- **Only that store touches the memory files.** A `~/.claude/projects/*/memory/`
  directory is harvested and re-rendered only by the store the installed hooks
  name. Any other store is refused, whether a `DATABASE_URL` pointed at a
  scratch database, a test, or `particles memory consolidate --store <other>`:
  it neither reads the memory files into itself nor writes its beliefs into
  `MEMORY.md`, and the refusal is recorded with its reason. A project-scope
  install (`--project`) binds its own repository's directory the same way.

What a session is **shown** from that store is a separate choice, and you make
it with one line of config.

### Choose what a session sees

```yaml
claude_code:
  observer_scope: project   # the default: global beliefs plus this project's
  # observer_scope: store   # every session sees the whole store
```

With `project`, the default, a session reads the store **through its
project**. It sees:

- **global beliefs**: anything you deposited by hand (a web page, a document),
  your user-level rule files (`~/.claude/CLAUDE.md`), and anything you have
  widened (below); plus
- **beliefs observed in this project**: those with at least one source that was
  harvested here. A belief seen in two projects is in view for both.

Its digest, its `MEMORY.md` region and its searches leave out another
project's beliefs and harvested material that could not be attributed to any
project. Reads by id, the store-wide listings (subjects, events, corpus
entries) and any tool called with `all_projects` still reach the whole store.
Nothing is stored on the belief to make this work: a belief's projects are
read from the `project:` tag on the sources it came from, each time it is
read. That makes it a reading
lens, not a partition. Storage is shared, maintenance (`lint`, `review`, `curate`,
the nightly consolidation) still sees everything, and switching back is the
same one line. The digest header says which view it is and how many beliefs
are in scope, and the `MEMORY.md` region ends with a comment naming its
observer. **It is a relevance scope, not access control:** one owner, one
store, and the whole store is one flag away.

With `store`, the session-start digest ranks *all* of the store's ACTIVE
beliefs, so a belief learned in project A appears in project B's sessions, and
the `MEMORY.md` projection writes that same view into each project's file.
Choose it if you want every project's memory everywhere; a rule you want in
every project is better widened (below). A `config.yaml` copied from an older
sample names `store` explicitly, so an upgrade keeps it; `particles init
claude-code` says so in its next steps rather than rewriting your choice.

A git worktree is the same project as its repository (§ What the hooks do), so
a session in a worktree sees its repository's view.

**Before it takes effect, the store needs its project keys brought up to
date**, because older versions stamped a per-worktree name, or nothing:

```bash
particles memory rescope --dry-run     # what would change; writes nothing
particles memory rescope               # adds each source's project key; never removes a tag
```

`particles init claude-code` runs it for you on every install or re-run. Until
it has run once on a store, `observer_scope: project` stays store-wide and the
digest says so, so an upgrade never silently empties your digest;
`particles hook doctor` reports that state. `rescope` lists two things worth
reading. *Unattributed* sources were harvested but cannot be traced to a
project (typically transcripts audited before this existed, whose session files
are gone); they are in view for no project until you attribute them:

```bash
particles memory rescope --default-key .                 # all of them: this directory's project
particles memory rescope --assign <entry-id> <project>   # or one at a time
```

Sources whose only project no longer exists on this machine are also listed
so you can give them a live one. `init` names both counts, and the lapsed
beliefs, in its next steps, with the command for each. It never assigns a
project for you: which project a source belongs to is your decision.

**Agent writes are never global by omission.** Something an agent saves
through an MCP server that has no project binding, or through the
memory-server facade, carries a `scope:unattributed` marker, so it reads as in
view for no project rather than for every project. Writes saved before this
change only change when you say so:

```bash
particles memory rescope --mark-agent-writes --dry-run   # what would be marked, and every depositor it did not match
particles memory rescope --mark-agent-writes             # one recorded event per entry
particles memory rescope --unmark <entry-id>             # reverse one mark
```

A depositor the dry run lists as unmatched, an agent identity you have since
renamed, joins with `--identity <name>`. `--default-key` never attributes a
marked entry; `--assign` does.

**Fix a wrong key.** A session that moved between checkouts can leave a source
with a key it should not have:

```bash
particles memory rescope --withdraw <entry-id> <project>
```

It refuses a source's last key, because removing it would change who sees the
source rather than repair it. With `--leave-unattributed` the last key may go,
and the source is left in view for no project, never for every project:
making something global is `widen`, below. Every one of these changes is a
recorded event naming the source and the key.

**Make a belief global.** "This rule I learned in one project is how I work
everywhere" is your call, so it is yours to record:

```bash
particles memory widen p-4fbcc320            # one belief
particles memory widen --entry <entry-id>    # every belief from one source
particles memory widen p-4fbcc320 --revoke   # take it back
```

The belief and its sources are untouched; the widening is a standing note the
lens consults. There is deliberately no way for the agent to do this itself.

**The MCP server has its own switch**, because it is launched per session and
is not specific to Claude Code. `particles init claude-code` registers it at
user scope with `--project-observer cwd`, so it is bound to the project of the
directory each session starts in; an existing Particles registration keeps its
executable and env pins and gains the flag plus any missing pin described
above, `--dry-run` shows the command, and `--remove` puts the registration back as it was. Without the
`claude` CLI on your path, `init` prints the command instead:

```bash
claude mcp add --scope user particles -- particles mcp serve --project-observer cwd
```

Outside a repository the directory is its own project, as Claude Code treats
it, so a session started in your home directory sees what earlier
home-directory sessions learned and no repository's. A server started at the
filesystem root runs unbound and says so. The server keys on the directory it
started in, and the hooks key on the directory a session was launched in;
those agree except for a session that moved between checkouts, where the
hooks fall back to the transcript directory's name. `particles hook doctor`
lists such sessions, and flags this directory when the two keys differ.

A project's key is its path with every character other than an ASCII letter
or digit turned into a dash, the name Claude Code gives its memory directory,
so two repositories whose paths differ only in such characters (punctuation,
spaces, accented or non-Latin letters: `/src/a-b` and `/src/a/b`) share one
key and see each other's beliefs. Claude Code already gives them one memory
directory, so Particles keeps the key and says so instead: each session end
records the repository it came from, a session that finds its key already
seen from another repository logs `project_key_collision`, and
`particles hook doctor` names both repositories. Moving one of them to a path
with a different key is the only way to separate them.

Its `query`, `particles_list`, `particle_search` and `graph_view` then return
that project's view, and say so in an `observer` field. Passing
`all_projects: true` to any of them reads the whole store for that one call,
and says that too. Looking a belief up by id (`particle_show`) is never
filtered. What the agent writes through a bound server is attributed to that
project: a deposit carries the project's key whatever tags the agent passes,
and an assertion may cite an existing source only if it is one of that
project's. An as-of read through a bound server says its projects are
today's attribution, not what a session saw then. A link the agent writes with `link_add` must join two beliefs that
are already in view for exactly the same projects. Linking two beliefs pools
their sources, so a link across scopes would move a belief into another
project's view, or into every project's when the partner is global. The server
refuses such a link; an operator can still make it with `particles links add`.
Every server shares one agent identity, so a bound server also changes only
beliefs in view for its project: retracting, superseding, tagging, untagging or
linking a belief another project sees is refused, and a server bound to that
project, or the operator, can make the change. An HTTP agent key minted under
`mcp:claude-code` shares that identity, and an unbound one names its own
project ([SECURITY.md](https://github.com/LinkedParticles/particles-engine-py/blob/main/SECURITY.md#deployment-posture-authentication-and-the-read-surface)). Project scope stays a relevance
default rather than access control; the refusal keeps one project's session
from rewriting another project's memory by accident.
Leave the flag off and the server behaves exactly as before.

**Two projects that disagree both keep their answer.** Once the store has
been rescoped, a newer claim retires an older one only when every project that
currently states the older claim also states the newer one. If project A's
memory says the default branch is `main` and project B's says `master`, both
beliefs stay: each session sees its own, and neither project's edit can retire
the other's. A project still updates itself: when A's memory changes `main` to
`trunk`, A's old value is retired as before. A line both projects state stays
while either still states it, and a project's view follows what its memory
file says *now*: a line the file has dropped leaves that project's view even
while the other project keeps it.

Each such disagreement is recorded as a contradiction between the two beliefs,
so nothing is decided silently. `particles lint` lists it as a `CONTRADICTION`
finding (it needs no model call to do so), and
`particles links list <id> --kind contradicts` shows the pair. You are the
one who sees both projects, so resolving it is yours: widen one belief, retract
it, or leave both. A global belief of yours (a hand-written note, a user-level
rule) is never retired by a project's memory: when a project contradicts it,
the disagreement goes to `particles review` instead.

Measured on the two-project fixture (`docs/benchmarks/observer-scope.md`),
every line each project states is in view for that project, where before
this a shared-subject fact was out of view about a third of the time. That is
why `project` is now the default. One limit: in a small project, the
owner-relevance lift (`owner_lens.rank_lift`) may promote nothing, because
beliefs about you there need a larger lift than the store-wide setting
gives. The project's digest is then the one it would have had without the
lift.

### Other ways to narrow it

- **Choose what the first run reads.** `particles init claude-code --no-audit`
  installs the hooks and audits nothing; then run
  `particles audit ~/.claude/projects/<project>/memory` on only the
  directories you pick. This limits what arrives up front. The hooks still
  harvest each project as you work in it.
- **Give one repository its own store**, when what you need is a real boundary
  (a client's code, something you will share) rather than relevance. From that
  repository:

    ```bash
    particles init claude-code --project --store <handle>
    ```

    The hooks land in that repo's `.claude/settings.local.json` and name
    `<handle>` (created if it does not exist), so sessions in that repo read
    from and harvest into that store alone. A `--project` install is about
    this project only: it seeds the projected region into **this project's**
    `MEMORY.md`, audits **this project's** memory directory, and registers
    **this project's** rule documents (not your user-level ones). Two things
    to know:

    - It does not switch off a user-level install. Claude Code runs the hooks
      from every settings file that applies, so with both installed that
      repo's sessions get both digests and are harvested into both stores.
      Run `particles init claude-code --remove` first if you want per-repo
      stores only.
    - Lines folded out of a project's `MEMORY.md` are archived per project
      (§ The MEMORY.md projection) and harvested into whichever store that
      project's hooks name.

## What the hooks do

**Session start: the digest push.** `hook session-start` renders the store's
memory digest (one line per
ACTIVE belief, ranked by effective confidence, contested beliefs flagged) and
injects it as `additionalContext`, so the agent's standing knowledge is *in
the context window* before the first prompt, not behind an MCP tool it may
forget to call. A `resume` session already replays its prior context, so the
push is skipped there; `startup`, `clear`, and `compact` get a fresh render.
A belief is flagged `contested (inconsistency) by <id>` when an open
INCONSISTENCY names it. Besides the ones extraction files, the nightly cycle
opens one when it confirms that two of your notes disagree, so a
session learns of a contradiction the morning after the second note is
harvested. Every claim of that disagreement carries the same id, and
`particle_show <id>` names both sides, their notes and the reason. Correcting
the wrong note clears the flag on the next run.
Two budgets bound the injection: `mcp.recall.digest_max_beliefs` (default 200)
and `claude_code.digest_max_bytes` (default 9 000, truncated on a line
boundary with a disclosed footer). The hook never injects more than 9 500
bytes, whatever the setting: Claude Code passes the model only a short
preview of hook context over 10 000 characters.

The push is deliberately small because rules and facts want different
treatment. A *rule* ("commit, push, and deploy are separate go-aheads") wants
to be in the prompt every session; that reliable presence is the digest's
job, and why it ranks standing, high-confidence beliefs first. A *fact* (the
port a service ran on in May) wants to be **retrievable, not resident**;
that's the MCP query path, and it's why the digest never tries to carry the
store. Ranking composes effective confidence with usage (beliefs that keep
earning recall rise), so the budget is spent on what sessions
actually use, not on whatever was written most recently. A recall is cheap
too: the `query` tool returns the answer and only the beliefs it cites, each
in a compact form, about 1,500 characters a call rather than the whole
records of every retrieved belief
([what the query tool returns](querying.md#what-the-query-tool-returns)).

**Session end: the harvest.** The SessionEnd hook does not harvest while the
session waits. It runs a small launcher, using only Python's standard library,
that queues the session under `<claude_code.state_dir>/session-end/`, starts
`particles hook session-end-worker` in the background, logs a
`session-end-handoff` line and exits, in well under a second even on a busy
machine. The worker harvests every queued session, then re-renders each
`MEMORY.md` once, so several sessions ending together cost one harvest, not
one each. It logs one `session-end` line per session with `"mode":
"worker"`, bounded by `claude_code.harvest.worker_deadline_seconds` (default
120). A worker stopped mid-harvest (the machine slept, you logged out) is
logged by the next one as `worker lost`, an error, and the session is
harvested again. An install from before 1.245.0 still harvests inside the hook:
re-run `particles init claude-code` to switch, and `particles hook doctor`
says when you need to.

The harvest deposits two kinds of material. This is *harvest, don't ask*; the
agent took no action to be remembered:

- **The session transcript, distilled, never raw.** A deterministic, LLM-free
  pass keeps user/assistant turns verbatim, elides each tool call to one line
  (`[tool: Bash — git status]`), and **drops tool results** (where payloads
  and secrets concentrate). A best-effort redaction pass then masks common
  credential shapes; memory files and rule files get the same pass.
  [SECURITY.md](https://github.com/LinkedParticles/particles-engine-py/blob/main/SECURITY.md#the-claude-code-harness-writes-your-sessions-into-the-store-and-the-store-into-your-sessions) states its limits. The
  result lands as **one corpus entry per session**
  (`claude-code://session/<id>`, `CONVERSATION`, `APPEND_ONLY`); a grown
  transcript appends a snapshot, and extraction reads only the turns it adds,
  with the turns before them shown as context; an unchanged one is a
  content-hash no-op.
- **Changed memory files.** Each `*.md` under the project's auto-memory
  directory deposits as `LOCAL_MARKDOWN` / `MUTABLE`, so an edited `MEMORY.md`
  is re-extracted with the right staleness semantics. The index lines of
  `MEMORY.md` (`- [Title](topic.md) — what it covers`) are left out when the
  linked file sits beside it: each only summarises a file that is harvested
  in full, and read as a claim it can contradict that file. Claude Code's own
  auto-memory stays enabled; the integration harvests it rather than
  fighting it. **A git worktree shares its repository's memory.** Claude Code
  keeps transcripts per working directory but auto-memory per repository, so
  a session in a linked worktree harvests, and re-renders, the *repository's*
  memory directory (`~/.claude/projects/<repository>/memory/`), and its
  deposits carry the repository's `project:` tag. The hook works this out
  from the session's launch directory by reading the worktree's `.git` file;
  it never runs `git`.
- **Deleted memory files.** When a memory file you or the agent deleted was
  harvested before, the hook records that it is gone, and its beliefs retire
  at the next extraction pass, with no model call. A belief another memory
  file still states is kept, so merging two files into one retires only what
  the surviving file dropped. Two kinds of deletion are held back for you to
  confirm: the first deletion the hook ever sees in a directory, and a
  deletion of more than a quarter of a directory's files at once (and at
  least five; `claude_code.harvest.max_absent_fraction`). While one is held
  back, the next session's digest ends with a line naming it, and `particles
  hook doctor` reports it. Run `particles memory absences` to see the files
  and the beliefs that would retire, then `particles memory absences
  --record` to confirm. A directory that could not be read in full records
  nothing. Against a remote engine nothing is recorded yet. Set
  `claude_code.harvest.record_absence: false` to turn the hook's half off.
- **Catch-up sweep.** SessionEnd doesn't fire on a crash or SIGKILL, but the
  transcript persists on disk, so after handling the current session the hook
  re-checks up to `claude_code.harvest.catchup_limit` (default 5) recent
  transcripts and harvests any whose content moved. It reads the transcripts
  of every directory that belongs to the session's project, the main
  checkout's and each linked worktree's, so a worktree session killed before
  its SessionEnd is picked up by the next session end in the same project. The corpus itself is the
  harvest state; a session missed because the store was unreachable is simply
  retried at the next session end.

**Extraction is deferred by default.** Deposits are LLM-free; beliefs
materialise when extraction runs: `particles extract --all-pending`, the
first-run audit, or (opt-in) `claude_code.harvest.extract_inline: true`
extracts inside the hook, bounded by
`claude_code.harvest.max_extract_entries_per_session` (default 3). Until then,
a belief learned in session *N* appears in the session-*N+1* digest only if
extraction ran in between.

**What extraction costs.** An unchanged memory file costs nothing: it is not
even re-deposited. A memory file edited in several sessions between two
extraction passes costs one call, not one per edit, because only its newest
pending version is extracted (see [Mutable local
sources](../operator-guide/mutable-local-sources.md#only-the-newest-pending-version-is-extracted)).
Session transcripts are the larger share of the bill, and a long transcript
that grew is re-extracted only from where it changed.

**Extraction needs a provider.** Background extraction calls the model
configured for the `extraction` purpose, so it needs an API key or a local
provider. An earlier release could ask the session's own agent to extract its
transcript instead; that was withdrawn. An install made while it was on still
carries a `Stop` hook entry that now does nothing: re-run `particles init
claude-code` to remove it, and `particles hook doctor` reports it until then.

## The MEMORY.md projection

With the hooks installed, `MEMORY.md` stops being an append-only scratch file:
a **sentinel-delimited region at the top of the file** is regenerated from the
store at the tail of every harvest cycle, so what the agent recalls
at session start is the *reconciled, ranked, decayed, contradiction-flagged*
store, not the raw accumulation:

```markdown
<!-- BEGIN PROJECTED: memory-index (manifest: ~/.particles/claude-code/memory.yaml) -->
- Owner prefers general mechanisms over per-genre extractor defaults `p-3f9a2c1d`
- DCO is enforced; every commit needs `git commit -s` `p-71b0de00`
- ⚠ contested — CI floors at Python 3.11 (vs. p-9c447100) `p-08d3e100`

<!-- sources: p-08d3e100, p-3f9a2c1d, p-71b0de00 -->
<!-- END PROJECTED: memory-index -->
```

**What the region is.** A deterministic ranked-bullet view: one line per
ACTIVE belief, ordered by effective confidence, contested beliefs flagged
rather than hidden, each line carrying its `p-<shortid>` drill-down handle
(resolve it with the MCP `particle_show` tool for full provenance). No LLM is
involved in the render: it is free, offline-capable, and byte-stable for a
given store, which is what lets the harvest recognise its own output and never
re-ingest it. Everything **outside** the region stays yours and Claude Code's:
the agent keeps appending memories below; the harvest picks them up. If you
edit *inside* the region, nothing is lost; the edited region is deposited as
authored input on the next cycle and reconciled into the store before the
region is re-rendered.

**Rule files stay out of the region.** The `AGENTS.md` and `CLAUDE.md` files
that `particles rules sync` tracks are in the store too, and their flat,
imperative sentences rank high: on one real store they took 54 of the
region's 60 lines. They are operating documentation that Claude Code reads
from the files themselves (a root file at every session start, a nested one
when a session works in that directory), so the region leaves out any belief
whose current sources are all rule files. A belief that a memory
file also states stays in, and rule-file beliefs remain available to `query`,
the digest and every other surface. The excluded source tags are
`agent_memory.projection.exclude_source_tags` in `config.yaml` (default
`[rule-file]`). The setting is read at render time, so it applies without
editing `memory.yaml`; `[]` restores the unfiltered region.

**Fold-and-archive (default-on).** An index line below the region, the
`- [Title](file.md) — hook` pointer Claude Code writes for each memory file,
is moved (never deleted) to that project's append-only archive,
`~/.particles/claude-code/projects/<project>/MEMORY.archive.md`, only while
the region carries that file. Two things must hold in the same
cycle:

- the file's current content has been extracted, so a memory written in the
  session that just ended keeps its pointer until a later cycle (usually the
  nightly `memory consolidate`) has extracted it;
- the region just rendered shows at least one belief that the current
  version of the file states.

When either stops holding, the pointer comes back below the region on the
next cycle, taken from the archive. A pointer to a file you deleted does not
come back.

Pointers to your standing rules and to what Claude knows about you never
fold. When the topic file's frontmatter `metadata.type` is `feedback` or
`user`, its pointer stays in `MEMORY.md` whatever the region shows, and one
an earlier version archived comes back on the next cycle. The region ranks
beliefs by confidence, which does not keep a rule in view, and a rule out of
view is a mistake repeated. The list is
`agent_memory.projection.never_fold_types` in `config.yaml`; a file with no
type folds as described above. Every other line below the region (an inline note, a heading, a
pointer to a missing file) stays where it is, because the store records which
file a belief came from but not which line. One pointer line,
`*Older agent memories were consolidated…*`, marks that something was folded.
The archive is itself harvested as corpus input, under that project's key,
and a pointer that folds twice is archived once.

Each SessionEnd record in `hooks.jsonl` says what happened: `folded`,
`reinstated`, `fold_held` (the lines kept, counted by reason: `not-a-pointer`,
`not-extracted`, `not-in-region`, `protected-type`) and the file's size
(`memory_md_lines`, `memory_md_bytes`). Claude Code loads only the first 200 lines / 25 KB of
`MEMORY.md`, and the index sits below the region, so `particles hook doctor`
warns once the file passes 90 % of either limit. Opt out of the fold with
`agent_memory.projection.fold_authored_lines: false` in `config.yaml`; with it
off, nothing is folded and nothing is brought back.

**Editing the manifest.** The region is driven by a standard projection
manifest at `~/.particles/claude-code/memory.yaml`, yours to edit:

```yaml
name: memory-index
sections:
  - title: "Memory index"
    query: null            # no semantic refinement; rank purely by eff. conf.
    top_k: 60
    min_confidence: 0.30   # the noise floor
    render: bullets        # deterministic ranked bullets, never LLM prose
max_lines: 120             # document budget: headroom under the 200-line load cap
max_bytes: 16384
```

Add per-topic sections (`tags:` / `subjects:` per section), pin claims the
ranking misses with `select.allow`, exclude noise with `select.deny`,
or tighten the floor and budgets. `max_lines` / `max_bytes`
truncate in rank order, lowest effective confidence dropped first,
`select.allow` pins exempt. You can re-render on demand with
`particles project ~/.particles/claude-code/memory.yaml
~/.claude/projects/<project>/memory/MEMORY.md --splice memory-index`.
On this manifest the verb runs the same render-splice cycle as the SessionEnd
hook: the same backup, fold and per-project snapshot, so the next session's
hook finds the region unedited. It refuses a region holding edits the hook has
not deposited yet, any region other than `memory-index`, any target that is not
a Claude Code `MEMORY.md`, and a store the installed hooks do not name.

**Safety posture.** The splice runs only after the same cycle's harvest of
`MEMORY.md` succeeded; the write is atomic (temp file + rename); the pre-splice
file is backed up one-deep to
`~/.particles/claude-code/projects/<project>/MEMORY.md.pre-render` (one backup
per project, so another project's session never overwrites yours);
and damaged sentinels (a deleted `END` line, a duplicated pair) make the cycle
**refuse and skip** rather than regenerate your file. Deleting the region
opts that file out; re-run `particles init claude-code` to re-seed it. The
region is compared with **that project's own last render** to decide whether
anyone edited it: an unedited region is stripped before harvest, so the
store's rendered bullets never come back in as if you had written them, and an
edit you make inside the region is still harvested as yours. With
the projection active, the session-start digest push checks the region's
`<!-- sources: … -->` trailer first: if the loaded file already *is* the
current view it injects nothing, and if the store moved since the last render
it injects only the difference. When that check cannot finish in its share of
the hook deadline (a busy machine, an engine still warming up), a session that
loaded the region the projection last rendered keeps it and gets nothing
more, logged as `"outcome": "degraded"` with the load average; without such a
region it gets the full digest. Disable the whole feature with
`agent_memory.projection.enabled: false`.

A line in the loaded region can stop holding before the next render: a later
session superseded it, a claim it rested on was retracted, or you retracted
it. Before the freshness check, the hook reads the status of every id in the
loaded region's trailer and puts a short section at the top of the session's
context, headed "Lines in the loaded MEMORY.md the store no longer holds as
current". Each line names the belief, its text and what happened to it, in
words that say what happened rather than that the line is false: superseded
by a named newer claim, set aside when a conflict was resolved against it,
held for review, retracted, or deleted. A claim retired as replaced also
carries the `particles particle restore` command, unless the retirement
notice below it already does. The read gets
`claude_code.loaded_status_deadline_seconds` (default 1.5), taken off the hook
deadline before the freshness check takes its share; a slow or failed read
costs only this section, logged as `"loaded_status": "timeout"` or `"error"`.
The section lists at most `claude_code.loaded_retired_max_lines` (default 20)
lines, then counts the rest. The hook log records the named ids as
`loaded_retired`.

The region is otherwise re-rendered only when a session ends, so a start that
finds it stale also queues a re-render behind itself: when it named a line
that no longer holds, or found beliefs added since the render, it leaves a
render-only entry for the SessionEnd worker, which harvests the memory files
and re-renders the region as an ended session does, usually within 20
seconds. The running session's transcript is left for its own SessionEnd. A
start that only found added lines does this at most once per memory directory
per `claude_code.start_render_min_interval_minutes` (default 30); one that
named a retired line always does. The hook log records `render_handoff`
(`queued`, `worker-running`, `spooled` or `debounced`), the worker logs the
run with `"source": "start-render"`, and `particles hook doctor` counts these
runs apart from harvests.

**Git-versioned history (optional, off by default).** If you keep your memory
directory under git (`git init ~/.claude/projects/<project>/memory`) and set
`agent_memory.projection.git.enabled: true`, each render that changes the file
is committed for you with a structured message: a run id plus a ranking-delta
summary (which beliefs entered or left the index, and whether the top belief
changed). The result is a diffable, rollback-able history of the *view* (the
Letta-MemFS ergonomic) while the store stays the source of truth: a
`git revert` only rewinds the file, and the next render re-projects from the
store. The commit is a **bonus, never a requirement**: any git problem (not a
repo, nothing changed, no configured identity, a signing failure) is logged at
debug and skipped, and never affects the projection itself. Signing is **off by
default** (`--no-gpg-sign`) so an unattended session-end commit can't block on a
signing agent; set `git.sign: true` to respect your own `commit.gpgsign`, and
`git.author_name` / `git.author_email` to stamp a specific identity. Only files
under the memory directory are staged (never `git add -A`), and the internal
backup / snapshot / archive live outside it, so they never end up in your
history. The commit runs no program the repository names: git hooks and the
fsmonitor are switched off for it, and a repository whose own config sets a
filter, textconv or merge driver, or defines a hook, is skipped (`skipped:
command-driver-configured`). It starts no filter from your global git config
either, since one such as Git LFS can run a program the repository names: when
a filter applies to a file in the memory directory, the commit is skipped
(`skipped: filter-configured`). A merge you have not finished also skips it. See `config.yaml.sample` (or the operator guide's [Agent-memory
projection](../operator-guide/configuration.md#agent-memory-projection)
section) for the full knob set.

## The memory audit

Rot *prevention* (the hooks, the projection) pays off over weeks; rot
*detection* on the memories you already have is immediate:

```bash
particles audit ~/.claude/projects/<project>/memory     # harvest + extract + report
particles audit                                          # re-audit the store (no harvest)
```

The audit is a first-run census. To keep it running unattended, and to run
the reconcile, curation and projection passes alongside it, see
[Operator guide → scheduled consolidation](../operator-guide/scheduled-consolidation.md).
Contradictions and duplicates it names are resolved with
[lint and review](../operator-guide/lint-and-review.md) and
[co-evidential curation](../operator-guide/co-evidential.md).

```
Audited 23 memory files → 212 beliefs about 58 subjects.

  4 potential contradictions        (2 across files, 2 contested at extract time)
  11 likely-duplicate belief pairs  (unjudged similarity candidates; --judge to verify)
  7 probably-stale facts            (5 aged past their source's decay horizon, 2 expired)

  Also: 3 cited sources never captured · 6 beliefs have no resolvable subject
```

The audit **composes the existing finders** (lint, the store-wide
contradiction probe, `links suggest` duplicate candidates, the quality
dashboard) into complete per-class counts with a few leverage-ranked
exemplars each (claim text included), and every class ends with its next verb
(`particles review`, `particles curate --kind …`, `particles links suggest
--judge`, `particles deposit <url>`). The counts are hedged on purpose:
duplicates are unjudged cosine candidates until `--judge` runs the LLM
verdict pass, contradiction counts are LLM judgments over similarity-gated
candidates, and extractions from memory files carry self-reported (capped,
not benchmark-calibrated) confidence. The report says all of this rather
than overstate.

Contradictions are found in two passes. A probe on `llm.semantic_lint` reads
the most similar claim pairs, pairs from two different files first. Each pair
it flags is then read a second time on `llm.verification` (the default model
unless you route it elsewhere), this time with each claim's source passage,
file name and file date. Only the pairs the second reading confirms are
counted, and the report says how many were flagged and how many confirmed:

```
  contradiction check: the first pass flagged 18 of 200 probed pairs; a second reading (claude-sonnet-5) confirmed 4
```

The count is of disagreements, not claim pairs: when two notes disagree
through several claim pairs, or one claim disagrees with claims in two other
notes, the pairs that share a claim count once, and a line under the headline
says how many pairs were grouped. The split beside the count says how many
disagreements cross files and how many sit within one file. Set `audit.verify_contradictions: false` to count every flag,
and `audit.max_contradiction_verifications` (default 25) to bound the second
readings; a flag past that cap is named as unverified and not counted.

What to know before running it:

- **The deposits become your real store.** The audited corpus is the same
  store the hooks append to and `MEMORY.md` projects from. Re-running (or
  running `init` after `audit`, in either order) re-processes nothing:
  corpus dedup skips unchanged content and extraction skips COMPLETE
  snapshots.
- **The cost estimate always prints first.** It gives the extraction call
  count, the token projection, a dollar range at the configured model's list
  price, and the expected wall time, for example `Cost: ≈ $4.93–9.07
  expected, $37 ceiling at claude-sonnet-5 list price ($2/$10 per MTok)` and
  `Time: about 1.5 h, ~58 s per file`. It counts only the files the run will
  extract: a file already extracted and unchanged since is skipped, and the
  estimate says how many it skipped. Each call's output is a fixed part plus a
  part proportional to the characters it reads
  (`audit.estimate_output_tokens_per_call_base`,
  `audit.estimate_output_tokens_per_source_char`, with a per-model scale), so a
  long design document is priced by its length rather than as one more memory
  note, and the estimate prints the density it assumed. The expected range
  takes every call within `audit.estimate_output_spread` of its figure; a call
  whose output would pass `extraction.max_tokens` is billed that whole budget
  plus a retry at `extraction.retry_max_tokens`, and one that would pass both
  budgets is named as at risk of losing the claims past the cut. The range
  spans zero to every contradiction probe: the
  `audit.max_contradiction_probes` cap plus the probes extraction makes while
  it reconciles new beliefs, and to every second reading of a flagged pair
  (`audit.max_contradiction_verifications`). The ceiling is every call
  spending its full `extraction.max_tokens`, the high end's retries at their
  budget, and every probe and second reading. The defaults are fitted to two
  measured runs: 96 memory files that billed $7.97 and took 96 minutes, and 6
  design documents whose 317k output tokens the old flat per-call figure
  priced at about a quarter. The figure is priced from `llm.price_per_mtok`,
  which ships with the Anthropic list prices; prompt-cache and batch discounts
  are not applied, so it leans high.
  A model with no price entry (an OpenAI-compatible endpoint, for example)
  prints tokens only, with the config key to add a price under. Above
  `audit.confirm_call_threshold` estimated extraction calls (default 50) the
  CLI asks before spending, and the question repeats the dollar range and the
  time;
  `--yes` pre-confirms, `--estimate` prints and exits without depositing
  anything (`--estimate --format json` prints the estimate as JSON), and a
  non-interactive run without `--yes` aborts with the estimate shown.
- **The report ends with what the run actually cost.** The last line totals
  the tokens the providers reported for this run, per purpose and model, and
  prices them at list price with the prompt-cache and batch multipliers
  applied, for example `LLM usage: 96 extraction calls (claude-sonnet-5),
  312k input, 640k output tokens; 200 semantic lint calls
  (claude-haiku-4-5), 60k input, 4k output tokens; ≈ $9.20 at list price.`
  No Admin API key is needed: the figure comes from each response's own
  `usage` field. An unpriced model shows tokens only. `--format json`
  carries the same totals under `llm_usage` and prints the line to stderr,
  and the run's `CONSOLIDATION_RUN` event records them, so a cost history
  can be read back from `particles events`. `particles memory consolidate`
  ends its report the same way.
- **Transcripts are opt-in.** `--transcripts <dir>` harvests session
  `*.jsonl` transcripts newest-first, capped at
  `audit.transcript_max_entries` (default 20; `--max-entries` overrides).
  They are large, LLM-priced, and lower-signal than the distilled memory
  files, so they never ride the first run silently. Each one is dated to
  its session's first timestamp, as the SessionEnd hook dates it, so a
  claim about what a session did carries that session's day. Transcripts
  audited before 1.223.13 were dated to the day of the audit instead:
  `particles memory redate --transcripts <dir>` repairs their dates from the
  same folder. A claim whose text states the audit day ("On 2026-10-28 …")
  keeps that text, because a claim's wording is never edited; after the
  redate, `particles reindex --entry-ids <ids>` re-reads those transcripts
  against their sessions' days (a paid extraction, about what the audit
  cost for them).
- **A session that runs over several days dates each act by its own day.**
  A resumed session keeps writing to one transcript, so one session can span
  weeks. The saved transcript marks the turn where the day changes
  (`## User · 2026-09-14`), and an act is dated by the mark above it; the
  first day's turns carry no mark, so a session that stays within one day is
  saved exactly as before. Sessions extracted before 1.227 dated every act to
  the first day. `particles memory redate` lists them, and
  `particles memory redate --reread` re-reads them from their first day
  change after printing what it would retire and spend. It needs the raw
  transcripts: a session whose transcript Claude Code has already deleted
  cannot be repaired.
- **No key, no silent clean bill.** With no `ANTHROPIC_API_KEY`, a harvest
  audit refuses before touching the store (extraction is the audit's
  substance); a re-audit of a populated store still runs the structural
  finders and duplicate candidates but says
  `contradiction check skipped: no API key` in the report.
- **An incomplete audit says so, and exits 1.** When the contradiction check
  is skipped (no key, or the LLM becomes unavailable mid-run, for example an
  exhausted credit balance), the report's first line reads
  `(INCOMPLETE: contradiction check skipped, …)`, the probe stops instead of
  walking its remaining pairs, and the verb exits 1 with the command that
  finishes the job. The structural findings in that report still stand. Exit
  codes match `particles memory consolidate`: 0 complete, 1 report written
  but incomplete, 2 the audit did not start. `--format json` carries
  `"complete": false` beside `semantic_skip_reason`.
- **The projection renders at the end.** When the MEMORY.md projection is
  enabled, a successful harvest+extract pass finishes by re-rendering the
  `memory-index` region, so the activation moment leaves your `MEMORY.md`
  already consolidated.

`--output report.md` also writes the report to a file; `--format json` dumps
the full model; `--store <handle>` audits a named store. Presentation knobs
live under `audit:` in `config.yaml` (`exemplars_per_class`,
`transcript_max_entries`, `confirm_call_threshold`, and the cost bounds
`max_contradiction_probes`, `verify_contradictions` and
`max_contradiction_verifications`); detection thresholds stay with their
finders.

## The curation pane

The `particles-curation` plugin puts the curation queue in a pane beside the
conversation, in the Claude Code desktop app, the terminal and the VS Code
extension. The pane shows the same cards as the web UI's Curate screen and
offers the same actions on them (edit, retract, assign a subject, link a
suggested subject, resolve a conflict, affirm, snooze, dismiss). Both clients render one shared curation
core, so a card reads and behaves the same in each.

The pane also does one thing the web UI cannot. When the agent's Particles
`query` returns a belief that an open conflict contests, the pane lists that
conflict under **In this session**, with its card when the nightly card set
already holds it. The pane opens for it where the window docks panes, and
shows a short notice elsewhere.

### What it needs

- **A running engine.** The pane talks to one engine over HTTP, by default
  `http://127.0.0.1:8000`, and starts none itself:

  ```bash
  particles engine serve 127.0.0.1:8000
  ```

- **A key minted for the pane.** Curation writes need the operator role. A
  key for the pane alone can be revoked alone, and the event log records its
  actions under its own key id. Every operator key carries the one operator
  principal (`curation.operator_identity`, `operator:local` unless changed):

  ```bash
  particles engine keys create --role operator --principal operator:local --label "Claude Code pane" --output ~/.particles/pane.key
  ```

  A reader key gives a read-only pane. An engine on this machine that has no
  key at all serves the pane's reads and refuses its writes.

### Install

The plugin folder, `clients/claude-code-plugin`, is its own plugin
marketplace. In a terminal session, add it from the checkout you run
Particles from, then install it:

```text
/plugin marketplace add /path/to/particles-engine-py/clients/claude-code-plugin
/plugin install particles-curation@particles-local
```

In the desktop app, click **+** next to the prompt box, then **Plugins**,
**Add marketplace** with the same folder, then **Add plugin**. A plugin
installed at the user scope from a terminal also loads in the desktop app's
sessions.

The install asks for four options. `/plugin configure
particles-curation@particles-local` asks again later.

| Option | Default | What it is |
|---|---|---|
| Engine URL | `http://127.0.0.1:8000` | The engine to curate. One that is not on this machine must use https. |
| Engine key | none | The pane's key. Claude Code keeps it in secure storage, not in `settings.json`. |
| Particles MCP server name | `particles` | Where the pane watches the agent's queries for contested beliefs. |
| Reviewer id | `claude-code` | Recorded on each conflict resolved from the pane. |

### Use

Run `/particles` to open the pane. Its footer names the curation core's
version and the engine's, and lists any route the engine lacks. A form an
action needs (a revised claim, a resolution) opens in place of the card's
buttons.

The key is kept out of the model's context and the transcript, but not out of
reach of code running as you. Claude Code lets a plugin that runs earlier in
its chain observe this plugin's requests, and the agent's own tools run as
your user. A key minted for the pane alone limits what a leak can do, and
`particles engine keys revoke` ends it.

## Degradation and debugging

The hook verbs **never break a session**: on any failure (database missing,
engine unreachable, write-lock contention, or the internal
`claude_code.hook_deadline_seconds` deadline, default 10 s) they log and
exit 0 with no output. A memory outage costs you an empty digest, not a hung
session start.

Every hook invocation appends one JSONL line (timestamp, event, session id,
outcome counts, duration, error) to the hook log at
`~/.particles/claude-code/hooks.jsonl` (`claude_code.hook_log_path`
overrides). Transcript *content* is never logged.

```bash
particles hook log --tail 20                                  # is this thing on?
particles hook session-start --store memory < sample.json     # debug loop
```

Each `session-end` line also records the `project` it resolved and how
(`project_resolved_from`: `repository`, or `transcript-dir` when the launch
directory could not be identified and the hook fell back to the directory
holding the transcript).

Each line also carries `phases_ms`, the milliseconds each step took
(`freshness`, `digest` and `exposure` at session start; `transcript`,
`memory_files`, `sweep` and `projection` at session end), and, when the
deadline cut the run short, `interrupted_in`, the step it stopped in. A slow
hook therefore names its slow step. The harvest never mines use evidence:
`utility` reads `{"deferred": "consolidation"}`, and the nightly `particles
memory consolidate` mines every session harvested since its last run, so a
belief a session acted on is credited the following night.

`particles hook doctor --store <handle>` prints the memory directory a session
started from the current directory writes to, and whether that store is the
one the installed hooks name for it (`memory binding:`). A store that is not is
never harvested into from that directory and never renders into it; the
`session-end` log line carries the reason as `memory_skipped`. Hooks installed
before 1.70.2 pin no database and are refused the same way: re-run
`particles init claude-code` to pin one. It also lists **stray memory
directories**: before 1.147.1 a session in a linked worktree had the
projection create a `memory/MEMORY.md` beside its transcripts, a file Claude
Code never reads. They are harmless and are no longer created, harvested, or
re-rendered; `doctor` names them so you can delete them, and never deletes
anything itself.

## Privacy posture

- **Local-only by default.** The hooks read local files and write the local
  store. With a remote engine configured (`engine.base_url`), `session-start`
  uses the remote digest freely (read-only), but `session-end` **refuses to
  ship transcripts off-machine** unless you set
  `claude_code.harvest.allow_remote: true`; refusals are logged and the
  catch-up sweep back-fills once enabled. Against a remote engine the
  MEMORY.md region is rendered by the engine and spliced on this machine.
  Utility mining needs the store on the same machine and is skipped; see
  [Remote engine](../operator-guide/remote-engine.md#claude-code-hooks-against-a-remote-engine).
  `particles init claude-code --engine URL` installs that thin client: no local
  store, and each client's engine key in its own `0600` token file rather than
  in Claude Code's settings
  ([how](../operator-guide/remote-engine.md#installing-claude-code-as-a-thin-client)).
- **Distill-then-redact.** Only the distilled rendering is deposited; tool
  results never are. The pattern redaction is best-effort defence in depth,
  **not a guarantee**: review what scrolls through your sessions.
- **Stored, not ephemeral.** Deposits use normal archived mutability classes so
  excerpt-level provenance ("where did I learn this?") works. Prefer
  transcript-free beliefs? Set `claude_code.harvest.transcripts: false`
  (memory-file harvest only).

All hook knobs live under the `claude_code:` section of `config.yaml`, and the
projection's under `agent_memory.projection:`; see `config.yaml.sample` and
[Operator guide → configuration](../operator-guide/configuration.md#agent-memory-projection).

One gap this integration does not close on its own: your project's *rule*
files (`AGENTS.md`, `CLAUDE.md`) are frozen at deposit unless you opt them in,
so the store can keep asserting a rule you have since changed. See
[Refreshing mutable local sources](../operator-guide/mutable-local-sources.md).

## Uninstall

```bash
particles init claude-code --remove
```

Removes exactly the Particles-owned hook entries (everything else in your
settings survives) and reverts the store auto-create **only while the store is
still empty**; a store holding data is never deleted. It also deletes the
`~/.claude/skills/particles/` subdirectory and nothing beside it, so any skill
files of your own in that directory are untouched. The state directory
(hook log history) is kept; delete it manually if you want it gone.
