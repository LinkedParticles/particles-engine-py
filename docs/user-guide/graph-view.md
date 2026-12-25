# Graph view: seeing the epistemics

`particles export graph` renders a **scoped subgraph** of your store as a
single self-contained HTML file: no server, no build toolchain, no CDN. The
graph library (Cytoscape.js, MIT) and all data are inlined, so the file opens
over `file://` and works air-gapped.

What makes it different from every other memory product's graph view is what
it renders. The schema already *is* a graph (Subjects are nodes,
multi-subject particles are edges, single-subject particles are node
properties), so the view has no topology extraction step to get wrong.
Instead it spends its visual channels on the epistemics:

| Channel | Meaning |
|---|---|
| **Opacity** | [Effective confidence](concepts.md#confidence), computed at render time (never stored). Decay renders as literal fading; what drives it is [Operator guide → tuning](../operator-guide/tuning.md). A line that stands for several particles shows the best-supported one's. |
| **Edge width** | How many particles link the two subjects. A pair draws one line, and clicking it lists the particles, best supported first. |
| **Form** | [Status](concepts.md#status): solid = ACTIVE; dashed ghost = SUPERSEDED (with its successor chain in the panel); dotted amber = PROVENANCE_STALE; ☒ = RETRACTED tombstone. |
| **⚠ badge** | [Contested](querying.md#the-contested-badge); open the panel for the fired bases (`stance` / `divergence` / `inconsistency`) and the drill-down ids. |
| **Node size** | Utility evidence: how often the belief was demonstrably used. Display only; it never changes a confidence. |
| **Node shade** | The best-supported claim shown on that subject (a labeled display aggregate). For a neighbour of the anchor that covers its links within the render, never its own single-subject claims, which the render does not load. |
| **Position** | Subjects that share particles sit together (see [Links and groups](#links-and-groups)). An arrangement of the picture, never a claim the store makes. |
| **Bold blue** | A retrieval hit, in query scope. |

Click any node or edge to open the detail panel: every visual claim is one
click from its underlying particles: content, stored vs effective
confidence, status, provenance link, supersession chain.

## Scoped, always

A whole-store render does not exist. That is the anti-hairball rule,
and it is deliberate: a 10,000-node force layout answers no
question. Every render is anchored:

```bash
# One Subject's neighbourhood (1 hop by default; --hops up to graph.max_hops)
uv run particles export graph pluto.html --subject <subject-id>

# One query's retrieval set: the picture of the knowledge a query consults
uv run particles export graph answer.html --query "is Pluto a planet?"
```

Renders are bounded by `graph.max_nodes`, `graph.max_particles_per_subject`
and `graph.max_particles_per_link` (see `config.yaml.sample`); the overview of
a large neighbourhood is shaped by `graph.max_groups`,
`graph.group_members_listed` and `graph.max_overview_subjects`, and its
written titles by `graph.group_titles`, `graph.max_titled_anchors` and the
three `graph.title_*` knobs. When a cap binds, the page says so
("showing 150 of 412 subjects"), and the machine-readable census in the file
carries the exact counts. A capped view is a disclosed lower bound, never a
silent truncation. The static export states each one in a banner above the
picture, and the web UI states it where it applies (see [Notices](#notices)).

## Links and groups

A subject's neighbourhood shows more than the anchor's own claims.

- **Links between neighbours.** The render also loads the particles that link
  two of the subjects it shows, through the same lens as the anchor's own:
  the as-of instant, the confidence floor and, on a project-bound engine, the
  observer's view. It never adds a subject. A pair of neighbours shows at
  most `graph.max_particles_per_link` particles (default 3), the best
  supported first, and the line's width uses the exact count. When the cap
  leaves particles out, the line's panel says how many, and re-anchoring on
  either subject of the pair lists them all.
- **The cut.** When a subject has more neighbours than `graph.max_nodes`, the
  render keeps the ones that share the most particles with it, and breaks a
  tie on confidence.
- **Groups.** Subjects that share particles are grouped and listed together.
  The web UI draws each group as one sector of the ring, with a gap either
  side, and puts a crowded neighbourhood on several concentric tracks so that
  its subjects stay large enough to read. The static export lists the groups
  in the same order on one ring.

A group is computed from the links at render time and stored nowhere. It
changes no confidence and no ranking. Most changes to the store leave the
groups as they were; a change to one link can occasionally regroup several
subjects, so two renders at two instants may arrange the same subjects
differently.

Setting `graph.neighbour_links: false` restores the earlier render: the
anchor's own particles only, the cut by best confidence, and no groups.

## The overview of a large neighbourhood

A subject with more neighbours than `graph.max_nodes` has a second view, the
overview. It counts every neighbour and draws none of them.

- **Parts.** The engine groups the whole neighbourhood by the particles its
  subjects share, with no cut, and divides it into parts: the
  `graph.max_groups` largest groups (default 12), the smaller groups counted
  together, and the subjects in no group. Every neighbour is in exactly one
  part, so the overview has no "showing 150 of 906" notice.
- **The subjects in no group.** They share particles with the anchor and
  with no other neighbour, and the part is captioned for that: "linked only
  to" and the anchor's name.
- **Captions.** A group is captioned by its three most-linked subjects and a
  count of the rest, for example "uv.lock, pyproject.toml, main and 133
  more". A caption lists a group's largest members. It does not say what
  the group is about: a group of models or repositories reads well, and a
  group of record numbers or one led by a subject that links to everything
  does not. Open the part or read its member list for those. The store does
  not assert a caption, and no model writes it.
- **Titles.** A group may also carry a title, shown above its caption.
  A title is one line a model wrote from the store's claims
  about the group's most-linked members, for example "Security audits
  pinned to commits" above "15383730, b93c86e8, 342ede50". See
  [Titles](#titles) below.
- **What a part shows.** Its area is how many subjects it holds. The width of
  its line to the anchor is how many particles it shares with the anchor, and
  its shade is the best-supported of those. A band round it shows the share of
  each kind among its subjects.
- **Opening a part.** Select a part to list its most-linked members, then
  open it. The engine returns the ordinary subject render of the anchor with
  that part's subjects: their links, their particles and every encoding in
  the table above. A part larger than `graph.max_nodes` is cut and says so.
- **Kind.** The kind filter lists the classes the subjects carry
  (`subject_class`, as stored) and shows how many subjects of one class each
  part holds. It covers only the subjects that have a class.
- **Links between parts.** Pointing at a part shows how many particles it
  shares with each other part. Such a line is a count. It lists no particle:
  open a part for the links inside it, or anchor on a member to read the ones
  that cross.
- **An opened part is drawn without the anchor**. Every subject of
  a part links to the anchor, so a line to it from each one says nothing
  and crosses the middle of the picture. The web UI draws the part's
  subjects and the links among them, and names the anchor in the line above
  the picture with the particles the part shares with it. Selecting a subject
  lists the particles it shares with the anchor first. The *Subjects* view
  of the anchor draws it at the centre with its line to each subject shown.
- **A crowded group opens as its own groups**. A group with many
  lines running between the groups inside it is too crowded to read as one
  picture. The engine divides that group's subjects again, as it divided the
  neighbourhood, and the web UI opens the group as a second overview: its own
  groups, each counted and captioned, with a line between two of them
  wherever they share particles. Opening one of those draws its subjects. A
  group is crowded when `graph.part_groups_min_crossing_lines` lines or more
  (default 31) join two different groups inside it, where a line is a pair
  of subjects that share a particle. The line above the picture states both
  counts, names each level, and each name leads back to that level. The
  *Groups* and *Subjects* control on a group switches between its groups and
  the picture of all its subjects, whichever way it opened. A group inside a
  group has a caption and no written title, and there is no third level: it
  always opens as its subjects.
- **The subjects linked only to the anchor open as a list.** No line joins
  any two of them, so the web UI lists every one: its name, its class when
  it has one, and the particles it shares with the anchor, most first. A row
  opens the particles the render loaded for that subject. For a subject past
  `graph.max_nodes` the row gives the count and a link that anchors on it.
- **A very large neighbourhood.** The overview reads the links of at most
  `graph.max_overview_subjects` neighbours (default 2000), taking the ones
  that share the most particles with the anchor. Any beyond that are counted
  with the subjects in no group, and a notice says how many. That part is
  then captioned "ungrouped subjects", since the links of some of its members
  were not read. Lines can join those subjects, so the web UI draws that
  part as a picture and does not list it.

The web UI opens the overview when the node cap would cut the neighbourhood,
and offers both views (Groups and Subjects) on any subject. An overview shows
no contested mark, no status and no utility. Those appear once a part is
opened.

Like the groups of a subject render, the parts are computed at render time
and stored nowhere. They change no confidence and no ranking. A change to one
link can change a caption or move a subject to another part. When that
happens between the overview and opening a part, the opened render names the
part it shows and says that the subject has moved.

### Titles

A caption of record numbers or commit ids names real members and tells a
reader nothing. A title says what the group's members have in common.

- **What a title is.** Text a model composed. It is not a belief: it has no
  confidence and no source, and nothing cites it. The page sets it apart from
  every label that names a subject, keeps the caption beneath it, and names
  the model that wrote it. Selecting the group lists the claims the title was
  written from, each opening its particle.
- **When it is written.** Never by a render. The nightly consolidation cycle
  writes titles for the `graph.max_titled_anchors` most-connected subjects
  (default 10) whose neighbourhood is shown as an overview, and
  `particles graph titles <subject>` writes them for one subject. A group
  that already has a title is left alone, so most nights send nothing.
- **Inside a crowded group.** A group that opens as its own groups has a
  title for each group inside it, shown in the same way. They are written
  by `particles graph titles <subject>` and by the nightly cycle, one
  request for each crowded group that holds a group without a title. The
  groups inside a crowded group change from night to night more than a
  subject's own groups do, so the cycle writes these more often: at most
  one request a night for each crowded group of the subjects it covers. The
  model is told that these groups sit
  inside a larger one and is asked what sets each apart from the others. It
  is not sent the larger group's title, and an answer that repeats that
  title is not stored. Such a title lapses sooner than a group's own, since
  a small group changes its members more easily.
- **What is refused.** An answer of more than one line or more than 80
  characters, one that carries a URL or markup, one that repeats another
  group's title, and one that names the subject the overview is anchored
  on. The group then shows its caption.
- **What it is true to.** The store's claims. A title written from a claim
  that has since gone stale is stale with it. When a claim behind a title is
  retired, retracted or superseded, the title is withheld at once and
  deleted by the next run, and the group is titled again from what the store
  then holds.
- **Who sees it.** A reader is shown a title only when every claim it was
  written from is visible through that reader's own request: the as-of
  instant, the confidence floor and the project in view all apply. A reader
  who cannot see one of those claims sees the caption alone.
- **How long it lasts.** A title stays on its group while most of the
  members it was written from are still in the group, and most of the
  group's present most-linked members were in the group it was written for.
  One changed link does not move it. A group that has become a different
  group shows its caption until the next run.
- **What is sent to the model.** The names of a group's most-linked members
  and the text of the claims chosen about them, up to 32 claims a group at
  the defaults, read across every project in the store. They go to the
  provider configured for the `group_title` purpose and nowhere else. Route
  that purpose to a local model to keep the text on the machine.
- **Without a model.** An engine with no key for the `group_title` purpose,
  or with [egress refused](../operator-guide/no-egress.md) for it, writes no
  title and shows captions, as before. Titles already stored are still
  shown. `graph.group_titles: false` stops the writing.

```bash
# What would be sent, and the list-price estimate. Sends nothing.
particles graph titles "particles-engine-py" --dry-run

# Write the titles the subject's groups lack (asks before it sends).
particles graph titles "particles-engine-py"

# Delete every stored title of the subject.
particles graph titles "particles-engine-py" --clear
```

The command reads and writes the store directly, so it runs on the engine
host. With the engine in a container, run it there, for example
`docker exec -it particles-engine-1 particles graph titles "particles-engine-py"`.

## Notices

A render says what it left out. The web UI places each statement where it
applies, and none of them is a banner above the picture.

- **What the render shows** is stated once, in the line above the picture,
  with the anchor named by its label.
- **A limit on the picture** takes one muted line beneath that header, in a
  few words: "149 of 262 subjects drawn". A note, such as who wrote the
  group titles, sits beside it. Select the line to read every notice of the
  render in full. A render with no such limit and no note shows no line.
- **A cap on a list** is stated in the list. A subject's panel says how many
  of its claims it shows ("50 of 2,603 claims shown"), and a line's panel
  says how many of its particles.

The payload carries both forms. `disclosures` holds every sentence, which is
what the static export draws as banners. `notices` holds the same sentences
with what each one is: `kind` is `scope`, `limit` or `note`, `where` is
`view` or `panel`, and `short` is the few-word form.

## History and time travel

```bash
# Include retired ancestors as ghosts (page gets a "show history" toggle)
uv run particles export graph pluto.html --subject <subject-id> --history

# Render the graph as believed at an instant (as-of lens)
uv run particles export graph pluto-2000.html --subject <subject-id> --as-of 2000-01-01
uv run particles export graph pluto-2007.html --subject <subject-id> --as-of 2007-01-01
```

`--history` walks each in-scope particle's supersession chain and renders the
retired ancestors as dashed ghosts, with the directed chain in the panel.

`--as-of` renders the store's beliefs *as they stood at T*: visibility and
decay evaluate at T, while trust and the contested marker stay current
(the temporal-vs-judgment rule; the same lens the `query` verb takes,
described in full under [As-of time travel](as-of.md)). Retirements the store cannot date are
excluded fail-closed and counted in a notice. Export the same subject at two
instants, before and after a supersession, and you can watch a belief get
retired between the two files.

To try it cold, seed the throwaway demo store and anchor on the subject by
name. The script mints `Pluto`, `Solar System` and five more subjects, and
links both claims of the supersession chain to `Pluto` *and* `Solar System`,
so each renders as an edge between that pair:

```bash
uv run python scripts/seed_pluto_demo.py --db ./pluto-demo.db

DATABASE_URL="sqlite+aiosqlite:///$PWD/pluto-demo.db" \
  uv run particles export graph pluto.html --subject Pluto --history
```

Open `pluto.html`: seven subjects around `Pluto`, and *two* links to `Solar
System` where every other pair has one; the dashed one is the retired belief.
Click it to read the claim, its dates, and what replaced it; untick *show
history* to drop it from view. Clicking any other node opens that subject's own
claims instead, which is the point: the supersession is one feature of a normal
neighbourhood, not the whole graph. The rendered copy on the project site is
this exact export.

## Served: `GET /graph` and the MCP `graph_view` tool

The same render is available on the wire (shipped):
`GET /graph` on the FastAPI engine returns the identical `GraphData` contract
the static export embeds: one build, two presentations. Scope is mandatory
here too (an unscoped request is 422). All four scopes are
served: `scope=subject&subject_id=…`, `scope=query&q=…`,
`scope=inconsistency&inconsistency_id=…` (a contradiction's evidence: the
INCONSISTENCY record as the anchor plus its disputants with their true
statuses, the quarantined loser included; accepts a full id or a unique
prefix), and `scope=projection&manifest=…&section=…` (a manifest
section's deterministic selection, addressed by region id or exact title).
The same `hops` / `history` / `as_of` / `max_nodes` params apply, plus
`store` to target a non-default store. On a one-hop subject scope, `view`
chooses the shape: `subjects` (the default) is the subject render,
`groups` is the overview, and `auto` is the overview only when the node cap
would cut the neighbourhood. `part=<subject id>` opens the part of the
neighbourhood that holds that subject, using the `part` address an overview
gives for each entry of its `groups`, and `part_kind` names the kind of part
the caller expects. `members=all` lists every member of an opened part, up to
`graph.max_overview_subjects`, where the default lists the first
`graph.group_members_listed`. A part that is a group has the same
two views as the neighbourhood: `part` with `view=groups` returns
the group's own overview, with `enclosing` naming the group, and `part` with
`view=auto` returns it only when the group is crowded, as described above.
Each part of an overview states the two counts that decide it, `member_links`
and `cross_group_links`. `depth=2` reads `part` as a subject of a group
inside a group and returns that inner group's subjects. A part with no groups
of its own answers with its subjects and a note, never an error. A call with
`part` and no `view` returns what it returned before. The endpoint is bearer-gated and
rate-limited like `POST /query` (query scope drives a paid embedding); see
[Operator guide → remote engine](../operator-guide/remote-engine.md) for
standing the engine up and issuing the token.

In the web UI, contested rows link straight into the inconsistency scope:
the Curate tab's open-conflict card and any particle row's contested text carry
a "show the conflict" link that opens the evidence render with the panel
already listing the INCONSISTENCY and both disputants.

Over MCP, the read-registered `graph_view` tool returns the scoped
`GraphData` inline (how an agent hands you the picture of the knowledge it
consulted) and, when `engine.base_url` is configured, adds a `url` field
deep-linking the same scope on the unified web UI (`/app#/browse?…`), where
the render is interactive and carries the as-of scrubber. The tool's `view`
defaults to `auto`: for a subject with more neighbours than the node cap it
returns the overview, tens of kilobytes in place of a payload near a megabyte,
and `part` then opens one part. A crowded group opens as its own groups in
the same way, a few tens of kilobytes in place of a render of several hundred,
and `depth=2` with the `part` of one of those groups opens it. Pass
`view="subjects"` for the capped subject
render, and `members="all"` with `part` for the part's full member list,
which the tool leaves out by default. A group's `title` arrives with the model that wrote it and
the number of claims behind it; pass `title_basis=true` to get the ids of
those claims as well. A title is a label for the group. An agent cites the
claims and never the title.

## Options

| Flag | Effect |
|---|---|
| `--subject <id-or-name>` | Neighbourhood scope; accepts a subject id or an exact case-insensitive canonical name / alias (scopes are mutually exclusive) |
| `--query "<q>"` | Retrieval-set scope (top `graph.query_top_k` hits) |
| `--inconsistency <id>` | A contradiction's evidence: the INCONSISTENCY anchor + its disputants with their true statuses (full id or unique prefix) |
| `--manifest <path> --section <name>` | A projection manifest section's deterministic selection (region id or exact title) |
| `--hops N` | Neighbourhood radius (clamped to `graph.max_hops`) |
| `--history` | Include supersession-chain ghosts + a client-side toggle |
| `--as-of <ISO-8601>` | Single-instant as-of lens |
| `--max-nodes N` | Per-run node cap (clamped to `graph.max_nodes`) |
| `--min-particle-confidence X` | Cross-exporter floor on effective confidence; shared with [every exporter](exporting.md), set globally under [`exporter_common`](../operator-guide/tuning.md#cross-exporter-quality-threshold) |
| `--include-non-asserted` | Keep DECLINED / HYPOTHETICAL particles |
