# Getting started

Install, initialise a store, deposit your first source, extract
particles, and query, with citations.

## Install

```bash
pip install linkedparticles
```

That installs the `particles` CLI and the full engine. (Python 3.11+;
`pipx install linkedparticles` or `uv tool install linkedparticles` work
too and keep it isolated.)

Working on the engine itself, or want the bleeding edge? See
[Development setup](#development-setup) below. Everything else on this
page assumes the installed package.

### Or run it as a service

The pip install gives you the CLI against a local store. To run the engine
as a resident service instead (HTTP API, web UI, scheduled consolidation,
one data volume), pull the published image:

```bash
export PARTICLES_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker run -d --name particles \
  -e PARTICLES_API_KEY -e ANTHROPIC_API_KEY \
  -p 127.0.0.1:8000:8000 -v particles-data:/data \
  ghcr.io/linkedparticles/engine:latest
```

Then `http://localhost:8000/health`, and the web UI at
`http://localhost:8000/app` (it asks for the bearer). The full recipe,
including auth, volumes, the daemon, compose, Helm, and verifying the image's
provenance, is in [Running in a container](../operator-guide/container-deployment.md).

## Configure an LLM

Extraction and the semantic lint read your sources with an LLM. The
default provider is Anthropic:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

Providers are configuration, never code: any OpenAI-compatible endpoint,
including a local model, can serve any purpose via `config.yaml`
(see the [operator guide](../operator-guide/configuration.md)). Everything
else stays on your machine: the store is a local SQLite database, and only
the source text being extracted (or a question being answered) goes to the
model you configured.

## Initialise the store

```bash
particles db init
```

This creates the SQLite database (default: `./particles.db`) and
the blob directory.

## Deposit a source

`deposit` takes a URL or a local file path and writes it into the
append-only corpus, snapshotted and content-addressed:

```bash
particles deposit https://en.wikipedia.org/wiki/Douglas_Lenat
# entry_id:    3f2a1c8e-...
# snapshot_id: 9b4d7e2a-...

particles deposit ./article.pdf
```

For link-shaped sources (Reddit / Hacker News / Mastodon), the
deposit also follows the post's primary URL and records the
relationship; see the [operator guide](../operator-guide/troubleshooting.md)
for the follow-edges behaviour.

### Depositing RDF

An RDF document (Turtle, N-Triples, TriG, N-Quads, JSON-LD or RDF/XML)
is recognised by its extension and parsed rather than read by an LLM:

```bash
particles deposit ./coins.ttl
```

Extraction is then deterministic and free: one particle per triple, no API
call, every triple covered. Because a `.json` file could be many things, a
JSON-LD document needs either a `.jsonld` extension or an explicit
`--source-type RDF_GRAPH`.

These particles are the one place the store works in reverse: the **triple is
the assertion** and the readable `content` is generated from it, so an
imported graph is still findable by ordinary semantic query instead of sitting
in the store as opaque URIs. Labels come from the document itself, so a graph
that carries `rdfs:label`s reads as prose (`5 Pfennigs was minted at: Berlin
Mint`) while a bare triple dump reads as URIs. Entity URIs from a recognised
namespace (Wikidata, for instance) bind straight to the matching Subject
rather than being name-matched, which is why imported RDF tends to align with
what you already know instead of forking it.

Confidence comes from your trust policy rather than from the file, since a
parser has no opinion of its own. The exception is a document that annotates
its own confidence (an RDF 1.1 reification bundle or a named graph carrying a
confidence predicate); those values are read directly. Configure which
predicates count under `rdf.confidence_predicates`; there is no standard one
in RDF, so publishers differ.

## Extract particles

```bash
particles extract 3f2a1c8e-...
# or to extract every pending snapshot
particles extract --all-pending
```

The extractor calls the configured LLM to produce structured
claim-granularity particles with confidence + provenance + subject
resolution.

## Query

```bash
particles query "What was Lenat's role in building Cyc?" --show-particles
```

`--show-particles` prints the retrieved claims above the answer, ranked by
effective confidence, each one traceable to the exact snapshot it came
from. The [walkthrough](https://linkedparticles.org/walkthrough/) runs this
same example end to end, including setting per-source trust and watching
the ranking follow.

Add `--tag <path>` to restrict to a taxonomy subtree. See
[Querying](querying.md) for how to create a taxonomy, tag particles,
and the tag patterns and ranking that follow. Add `--as-of <date>` to ask
the same question of a past instant ([As-of time travel](as-of.md)).

## Export

```bash
particles export obsidian ./my-vault
particles export anki ./deck.txt
particles export wiki ./my-wiki
particles export logseq ./my-graph
```

See [Exporting](exporting.md) for the dry-run / cache / synthesis
options each exporter supports.

## Environment variables

Settings live in `config.yaml`: the file `PARTICLES_CONFIG` names, else
`~/.particles/config.yaml`, else the compiled-in defaults. Secrets never go in
that file. They come from the environment:

| Variable | Set it where | What it holds |
|---|---|---|
| `ANTHROPIC_API_KEY` | Where extraction runs (the engine, when you use one) | The model provider's key |
| `PARTICLES_CONFIG` | Anywhere | The path of the `config.yaml` to read |
| `PARTICLES_API_KEY` | The engine | The operator key the engine expects. Unset, the engine serves reads only |
| `PARTICLES_ENGINE_TOKEN` | A client | The key a client sends to an engine, as the value itself |
| `PARTICLES_ENGINE_TOKEN_FILE` | A client | The path of a file holding that key |

A client is anything that talks to an engine over HTTP: the CLI with
`engine.base_url` set, the Claude Code hooks and MCP server, and the
[git remote helper](git-remote.md). The [operator guide](../operator-guide/configuration.md)
lists the rest of the secrets.

### The engine token: a value or a file

A client needs a token when the engine asks for one. A keyed engine refuses
every write without one, and also every read when
`api.require_auth_for_reads` is set (answered with `401`). An engine on your own
machine with no key set serves reads without a token.

Set one of the two variables, never both. Both set is an error, and the client
stops rather than send no key.

- **`PARTICLES_ENGINE_TOKEN_FILE`** for anything long-lived: your shell profile,
  a hook, a server. The key stays out of the environment, so child processes,
  process listings and shell history never see it. The file is checked on every
  read: it must be an absolute path to a regular file (not a link), owned by
  you and readable by you alone (mode `0600`), in a directory you own that no
  one else can write, and hold the key on one line of at most 4 KiB. Windows
  cannot check file modes, so use `PARTICLES_ENGINE_TOKEN` there.
- **`PARTICLES_ENGINE_TOKEN`** for a single command, or where a secret store
  already injects environment variables (a CI job, a container secret).

An empty variable counts as unset. Give each client a key of its own, minted on
the engine's host, so you can revoke one without the others:

```bash
particles engine keys create --role reader --principal git-remote --output ~/git-remote.key
```

`--role reader` reads only, `agent` also writes as itself, and `operator` acts
with the operator's authority. Copy the file to the client, keep it at mode
`0600`, and point `PARTICLES_ENGINE_TOKEN_FILE` at it. Against an engine in a
container, run the command with `docker compose exec`, as
[Running in a container](../operator-guide/container-deployment.md) shows.

## What next

- [Concepts](concepts.md): particle, subject, status, confidence,
  provenance.
- [Querying](querying.md): tag filters, structural filters, MCP, ranking.
- [Exporting](exporting.md): exporter-specific workflows.
- [Graph view](graph-view.md): the store's epistemics as a picture.
- [Claude Code memory](claude-code.md): wire the store into an agent so
  deposits and recall happen without you running the verbs. By default one
  store serves every project; read
  [One store serves every project](claude-code.md#one-store-serves-every-project)
  before installing.
- The full CLI reference is at [`cli-reference.md`](../cli-reference.md);
  the workflow-oriented index at [`cli.md`](../cli.md).

Running this long-term rather than trying it out? The
[operator guide](../operator-guide/index.md) covers
[configuration](../operator-guide/configuration.md),
[lint hygiene](../operator-guide/lint-and-review.md), and
[tuning](../operator-guide/tuning.md).

## Development setup

To work on the engine itself, install [uv](https://docs.astral.sh/uv/) and
run from a checkout, then prefix every command above with `uv run`:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/LinkedParticles/particles-engine-py.git
cd particles-engine-py
uv sync
uv run particles db init
```
