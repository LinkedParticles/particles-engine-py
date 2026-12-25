# Reading the store's history with git

What did the store believe about a Subject last month, and when did it learn
or drop each claim? The store can answer that through git: a store is a URL
that `git clone` reads, and `git log`, `git diff` and `grep` then work on its
beliefs. The clone is a read-only view, and `git pull` brings it up to date.

## Set up the helper

git reaches a store through `git-remote-particles`, a helper the SDK installs
beside the `particles` command. git finds it by name on your `PATH`.

**Installed with `uv tool install`, `pipx` or `pip` into your environment:**
the helper is already on your `PATH`. Check with:

```bash
command -v git-remote-particles
```

**Installed in a virtual environment you do not activate** (a checkout, or a
pinned install that hooks run from): link the helper into a directory on your
`PATH`, such as `~/.local/bin`:

```bash
mkdir -p ~/.local/bin
ln -s /path/to/install/.venv/bin/git-remote-particles ~/.local/bin/git-remote-particles
```

The link names the install's path, so it keeps working when that install is
upgraded in place. When `command -v` still finds nothing, add
`export PATH="$HOME/.local/bin:$PATH"` to your shell profile.

Without the helper, a clone stops with `git: 'remote-particles' is not a git
command`.

## Give it a key

The helper sends the engine token set in `PARTICLES_ENGINE_TOKEN` or
`PARTICLES_ENGINE_TOKEN_FILE`. [Environment variables](getting-started.md#environment-variables)
says what each holds and when to use which. An engine on your own machine with
no key set needs none. A keyed engine answers `401` without one.

The helper reads the whole store, unscoped, so it needs a key that is not
bound to a project; a reader key is enough. A key bound to a project is
refused with `403`. Mint one on the engine's host:

```bash
particles engine keys create --role reader --principal git-remote --output ~/git-remote.key
```

Copy the file to the machine you clone on, keep it at mode `0600`, and set the
variable in your shell profile (`~/.zshenv`, `~/.bashrc`):

```bash
export PARTICLES_ENGINE_TOKEN_FILE="$HOME/git-remote.key"
```

The helper sends the key only to the engine you configured: the address in
`engine.base_url`, which must match the one you clone, spelling included:
`localhost` and `127.0.0.1` count as different engines. With no `engine.base_url`
set, it sends the key only to an engine on your own machine. A clone from any
other address is made without the key, so an address somebody gives you never
receives it.

If the CLI on this machine is not set up for the engine you clone from, name it
in your shell profile, or for one command:

```bash
PARTICLES_ENGINE_BASE_URL=https://engine.example git clone particles::https://engine.example my-store
```

Setting it in the profile also points the `particles` CLI at that engine.

The helper refuses a URL that carries credentials, so the key never goes in
the URL.

## Clone and pull

```bash
git clone particles::http://127.0.0.1:8100 my-store
cd my-store && git pull
```

Plain `http` is accepted for an engine on your own machine only. Reach any
other engine over `https`. A `?store=<handle>` parameter selects another
store the engine serves.

### History without the files

A clone writes one file per active belief, so a large store's working tree is
large: about 194,000 files and 930 MB for a store of that many beliefs. When
you only read the history with `git log`, skip writing them:

```bash
git clone --no-checkout particles::http://127.0.0.1:8100 my-store
```

On that store the clone took 30 s instead of 46 s and used 151 MB instead of
932 MB. `git log`, `git log --stat` and `git show` read the history as before.
Update the clone with `git fetch` and read `origin/main` (the store's default
branch): `git pull` would merge into a tree that was never written out.

To write out one Subject's files, check out only its directory:

```bash
git sparse-checkout set --no-cone '/subjects/*/<slug>/'
git checkout main
```

## What the clone holds

Each Subject is a directory, `subjects/<bb>/<slug>/`, where `<bb>` is the
first two hex digits of the SHA-1 of the slug. It holds `_subject.md`, the
Subject's name as a heading, and one file per active belief linked to it,
`<xx>/<id>.md`, named by the belief's full id, where `<xx>` is the id's first
two characters. A belief file holds the claim text and never changes, so git
dates it directly. Active beliefs with no Subject are under
`unlinked/<xx>/<id>.md`.

```bash
cat subjects/*/<slug>/*/*.md                         # what it believes about a Subject now
git log --stat -- ':(glob)subjects/*/<slug>/**'      # what it learned and dropped about it
git log --diff-filter=A -- ':(glob)subjects/*/<slug>/**'   # when each belief was added
```

git needs the `:(glob)` form of a pathspec to find a Subject without its
bucket.

Each commit records one change the store's history log holds, or one
operation's group of changes, such as one extraction of one source. Commit
dates are the times the store recorded each change. Messages name beliefs by
their full ids. A `Supersedes:` trailer names what a new belief replaces, a
`Replaced-by:` trailer names what replaced a retired belief, and an
`Effective:` trailer gives the time a fact took effect when the store learned
it late. An operator event's commit is named by the event's type, with its
ids in `Event:` and `Ref:` trailers. No commit carries an event's free-text
reason, so clones made with and without a key are the same.

## Limits

- The clone is read-only, and the helper refuses a push.
- It shows the whole store. A per-project view is not offered, so an
  `observer_project` in the URL is refused.
- After `particles corpus delete`, the store serves a history with the deleted
  content removed: each deleted belief is an empty `<id>.deleted` file. A
  clone made before the delete still holds that content, and its next pull
  stops and asks for a fresh clone.
- A clone made by an earlier version of the helper, whose commits were made
  differently, also stops at its next pull and asks for a fresh clone.
- The helper keeps its state under `.git/particles/<remote>/`, readable by you
  alone.
