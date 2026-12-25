/*
 * #/browse — the scoped epistemic graph route.
 *
 * The SPA half of "one build, two presentations": GET /graph
 * returns the same GraphData the static `export graph` artifact embeds, and
 * this route renders it via the shared graphRender.ts mount (the same §5
 * encodings the inline query-page graph uses). Everything epistemic arrives
 * server-computed — this route only picks the scope.
 *
 * Scope lives in the hash query string (#/browse?scope=subject&subject_id=…),
 * transcribing the GET /graph wire params one-to-one, so every render is
 * deep-linkable and the MCP graph_view tool's `url` field lands here. The
 * engine enforces the anti-hairball invariant server-side with 422 (a
 * whole-store render does not exist).
 *
 * A scope-less visit is an invitation to browse, not a dead end: it seeds
 * the render with the store's most-connected subject (GET
 * /subjects?order=degree&limit=1 — the server picks; this client holds no
 * ranking of its own) and says so, with the scope picker kept in view. The
 * hash stays bare #/browse — the seed is a dynamic default, not an address;
 * the shell's per-tab hash memory makes return visits sticky to wherever
 * you actually browsed.
 */
import { ApiError, GraphData, GraphGroup, GraphParams, ParticlesApiClient } from "./api";
import { renderMemberList } from "./graphList";
import { listedNotDrawn } from "./graphMarks";
import { renderOverview } from "./graphOverview";
import { CytoscapeCtor, hashParams, loadCytoscape, renderGraph } from "./graphRender";
import { particleHash, particleIdOf, renderParticleView } from "./particleView";
import { navigate } from "./router";

export interface GraphViewDeps {
  client: ParticlesApiClient;
  onNeedsSettings: () => void;
  /** The operator asked for this address by a press in the app (router.ts). */
  asked?: boolean;
}

// ---------------------------------------------------------------------------
// Params ↔ hash
// ---------------------------------------------------------------------------

/** Read GraphParams from the route's hash query string; null when unscoped. */
export function paramsFromHash(sp: URLSearchParams): GraphParams | null {
  const scope = sp.get("scope");
  if (
    scope !== "subject" &&
    scope !== "query" &&
    scope !== "inconsistency" &&
    scope !== "projection"
  ) {
    return null;
  }
  const p: GraphParams = { scope };
  if (scope === "subject") {
    const subjectId = sp.get("subject_id");
    if (!subjectId) return null;
    p.subject_id = subjectId;
  } else if (scope === "query") {
    const q = sp.get("q");
    if (!q) return null;
    p.q = q;
  } else if (scope === "inconsistency") {
    const iid = sp.get("inconsistency_id");
    if (!iid) return null;
    p.inconsistency_id = iid;
  } else {
    const manifest = sp.get("manifest");
    const section = sp.get("section");
    if (!manifest || !section) return null;
    p.manifest = manifest;
    p.section = section;
  }
  const hops = sp.get("hops");
  if (hops) p.hops = Number(hops);
  if (sp.get("history") === "true") p.history = true;
  const asOf = sp.get("as_of");
  if (asOf) p.as_of = asOf;
  const maxNodes = sp.get("max_nodes");
  if (maxNodes) p.max_nodes = Number(maxNodes);
  if (scope === "subject") {
    // The overview vocabulary: which shape, and which part of it.
    const view = sp.get("view");
    if (view === "subjects" || view === "groups" || view === "auto") p.view = view;
    const part = sp.get("part");
    if (part) {
      p.part = part;
      const kind = sp.get("part_kind");
      if (kind === "group" || kind === "smaller_groups" || kind === "ungrouped") {
        p.part_kind = kind;
      }
      // A part of a part.
      if (sp.get("depth") === "2") p.depth = 2;
    }
  }
  return p;
}

/**
 * What the route asks the engine for. A one-hop subject scope with no view in
 * the hash asks for `auto`: the overview when the node cap
 * would cut the neighbourhood, the subject render otherwise. A part with no
 * view asks for `auto` too: its own groups when it is crowded,
 * its subjects otherwise. A part of a part is always its subjects.
 */
export function requestParams(p: GraphParams): GraphParams {
  if (p.scope !== "subject" || (p.hops ?? 1) !== 1) return p;
  // An opened part is asked for with every member, for the list and for
  // finding a subject by name.
  if (p.part) return { ...p, members: "all", view: p.view ?? (p.depth === 2 ? undefined : "auto") };
  return p.view ? p : { ...p, view: "auto" };
}

// ---------------------------------------------------------------------------
// View entry
// ---------------------------------------------------------------------------

export function renderGraphView(
  container: HTMLElement,
  deps: GraphViewDeps,
  params: URLSearchParams,
): void {
  container.innerHTML = "";
  // One particle's own page (GET /particles/{id}): an address, not a scope.
  const particleId = params.get("particle_id");
  if (particleId && !params.get("scope")) {
    // A failed lookup offers the picker, with the id still in its field.
    renderParticleView(container, deps, particleId, () =>
      scopePicker(new URLSearchParams({ particle_id: particleId })),
    );
    return;
  }
  const p = paramsFromHash(params);
  if (p === null) {
    // No (complete) scope in the hash. A truly bare visit gets the seeded
    // browse; a partial/broken scope (scope=subject with no id) keeps the
    // picker-first behaviour — the operator was mid-edit, don't yank them.
    if ([...params.keys()].length === 0) {
      void seedAndRender(container, deps);
    } else {
      container.appendChild(scopePicker(params));
    }
    return;
  }
  // A link that searches for a particle id's text still renders the search it
  // names (rule 6), which holds nothing about that particle: say where it is.
  const named = p.scope === "query" && p.q ? particleIdOf(p.q) : null;
  if (named) {
    const note = banner("info", "This query is a particle id, and a search reads it as text. ");
    const open = el("a", "subject-link", `Open particle ${named.slice(0, 8)} →`);
    open.setAttribute("href", particleHash(named));
    note.appendChild(open);
    container.appendChild(note);
  }
  const view = el("div", "graph-view");
  container.appendChild(view);
  // These scopes re-run retrieval, so an address alone does not start one.
  if ((p.scope === "query" || p.scope === "projection") && !deps.asked) {
    const wait = banner(
      "info",
      p.scope === "query"
        ? `This address asks for the beliefs retrieved for “${p.q}”. `
        : `This address asks for section “${p.section}” of “${p.manifest}”. `,
    );
    button(wait, "Render it", () => void loadAndRender(view, deps, p));
    view.appendChild(wait);
    return;
  }
  void loadAndRender(view, deps, p);
}

/** The unscoped landing: pick a scope (a whole-store render does not exist). */
function scopePicker(params: URLSearchParams): HTMLElement {
  // Preserve the non-scope deep-link params (hops / history / as_of /
  // max_nodes) across a resubmit: this picker also renders on a fetch error,
  // and rebuilding the URL from the scope fields alone silently stripped
  // whatever the operator had set — e.g. losing &history=true while
  // correcting a malformed as_of.
  const extras: Record<string, string> = {};
  for (const k of ["hops", "history", "as_of", "max_nodes", "view"]) {
    const v = params.get(k);
    if (v) extras[k] = v;
  }
  const panel = el("div", "settings");
  panel.appendChild(el("h2", "", "Browse — pick a scope"));
  panel.appendChild(
    el(
      "p",
      "hint",
      "Every render is a scoped subgraph: one subject's " +
        "neighbourhood, or one query's retrieval set. A whole-store render " +
        "does not exist — that is the anti-hairball rule, and it is the point.",
    ),
  );
  const subjInput = fieldInput(panel, "Subject name or id", params.get("subject_id") ?? "");
  // A full id typed as a query is that particle, never a search for the
  // id's text: it opens the particle's page. The subject field is left
  // alone, because a subject's id has the same form.
  const openParticle = (v: string): boolean => {
    const pid = particleIdOf(v);
    if (pid) navigate("browse", { particle_id: pid });
    return pid !== null;
  };
  const subjGo = button(panel, "Render subject neighbourhood", () => {
    const v = subjInput.value.trim();
    if (v) navigate("browse", { scope: "subject", subject_id: v, ...extras });
  });
  panel.appendChild(el("p", "hint", "— or —"));
  const qInput = fieldInput(panel, "Query", params.get("q") ?? "");
  const qGo = button(panel, "Render query retrieval set", () => {
    const v = qInput.value.trim();
    if (v && !openParticle(v)) navigate("browse", { scope: "query", q: v, ...extras });
  });
  panel.appendChild(el("p", "hint", "— or —"));
  const pInput = fieldInput(panel, "Particle id", params.get("particle_id") ?? "");
  const pGo = button(panel, "Show particle", () => {
    const v = pInput.value.trim();
    // A value that is no full id is still asked for, so the page can say so.
    if (v && !openParticle(v)) navigate("browse", { particle_id: v });
  });
  for (const [input, go] of [
    [subjInput, subjGo],
    [qInput, qGo],
    [pInput, pGo],
  ] as const) {
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") go.click();
    });
  }
  if (Object.keys(extras).length) {
    panel.appendChild(
      el(
        "p",
        "hint",
        "Kept from the current link: " +
          Object.entries(extras)
            .map(([k, v]) => `${k}=${v}`)
            .join(", "),
      ),
    );
  }
  return panel;
}

// ---------------------------------------------------------------------------
// Seeded first render (scope-less visit)
// ---------------------------------------------------------------------------

async function seedAndRender(container: HTMLElement, deps: GraphViewDeps): Promise<void> {
  container.appendChild(el("div", "empty", "Finding a place to start…"));
  let seed: { id: string; name: string } | null = null;
  try {
    const top = await deps.client.subjects({ order: "degree", limit: 1 });
    if (top.length) seed = { id: top[0].id ?? "", name: top[0].canonical_name };
  } catch (e) {
    if (e instanceof ApiError && e.kind === "not-configured") {
      deps.onNeedsSettings();
      return;
    }
    // Seed lookup failed (old engine, transient error) — the picker is the
    // honest fallback, not a blocker.
  }
  container.innerHTML = "";
  if (!seed || !seed.id) {
    container.appendChild(scopePicker(new URLSearchParams()));
    return;
  }
  // The auto-chosen anchor must say so — an unexplained render disorients
  // ("why am I looking at this?"). Banner first, then the graph (the point
  // of the seeded landing is a rendered graph, not a form), with the scope
  // picker kept visible below it — in view, never hidden behind an empty
  // state, but not shoving the render below the fold either.
  container.appendChild(
    banner(
      "info",
      `Starting from “${seed.name}”, the most-connected subject — pick another below the render.`,
    ),
  );
  const view = el("div", "graph-view");
  container.appendChild(view);
  container.appendChild(scopePicker(new URLSearchParams()));
  await loadAndRender(view, deps, { scope: "subject", subject_id: seed.id });
}

// ---------------------------------------------------------------------------
// Fetch + render
// ---------------------------------------------------------------------------

async function loadAndRender(
  view: HTMLElement,
  deps: GraphViewDeps,
  p: GraphParams,
  notice?: string,
): Promise<void> {
  view.innerHTML = "";
  view.appendChild(el("div", "empty", "Rendering the subgraph…"));
  let data: GraphData;
  let cy: CytoscapeCtor;
  try {
    [data, cy] = await Promise.all([deps.client.graph(requestParams(p)), loadCytoscape()]);
  } catch (e) {
    view.innerHTML = "";
    if (e instanceof ApiError && e.kind === "not-configured") {
      deps.onNeedsSettings();
      return;
    }
    // A part is addressed by a subject it holds. In another
    // lens (an earlier as-of instant, a store that has since changed) that
    // subject may not be a neighbour at all, and the engine refuses the part.
    // The overview of the same subject is still there: show it and say why.
    if (p.part && e instanceof ApiError && e.status === 422) {
      await loadAndRender(
        view,
        deps,
        { ...p, part: undefined, part_kind: undefined, depth: undefined, view: "groups" },
        "That part is not in this subject's neighbourhood in this lens. Showing the overview.",
      );
      return;
    }
    const msg = e instanceof ApiError ? e.message : String(e);
    view.appendChild(subjectLinkifiedBanner("error", msg, p));
    view.appendChild(scopePicker(new URLSearchParams(hashParams(p))));
    return;
  }
  view.innerHTML = "";
  if (notice) view.appendChild(banner("info", notice));
  const bar = viewBar(p, data);
  if (bar) view.appendChild(bar);
  if (data.view === "groups") {
    // Each claim is fetched on its own: one that is gone must not hide the rest.
    renderOverview(view, p, data, async (ids) => {
      const settled = await Promise.allSettled(ids.map((id) => deps.client.particle(id)));
      return settled.flatMap((r) => (r.status === "fulfilled" ? [r.value] : []));
    });
  } else if (p.part && !data.enclosing && listedNotDrawn(data)) {
    // The subjects linked only to the anchor: no line joins any two of
    // them, so they are a list and not a picture. Inside a
    // part the subjects in no group link to other members of the part, so
    // that list's framing would be false and they are drawn.
    renderMemberList(view, p, data);
  } else renderGraph(view, p, data, cy);
}

/**
 * Where you are in a one-hop subject scope, and the way to its other view:
 * the overview of counted parts or the subjects themselves, and
 * for an opened part its caption with the way back. A part that has groups of
 * its own has the same two views, and inside one the bar names
 * every level, each the way back to it.
 */
function viewBar(p: GraphParams, data: GraphData): HTMLElement | null {
  if (data.scope_type !== "subject" || (p.hops ?? 1) !== 1) return null;
  const bar = el("div", "view-bar");
  const anchorName =
    data.nodes.find((n) => n.subject_id === data.scope_ref)?.label ?? data.scope_ref;
  const go = (over: Partial<GraphParams>): void =>
    navigate(
      "browse",
      hashParams({ ...p, part: undefined, part_kind: undefined, depth: undefined, ...over }),
    );
  // The part this page is inside, when it is a part's own groups or one of them.
  const enclosing = data.enclosing ?? undefined;
  const partGroups = data.view === "groups" && enclosing !== undefined;
  const opened = p.part && !partGroups ? (data.groups ?? [])[0] : undefined;
  const plural = (n: number, word: string): string => `${n} ${word}${n === 1 ? "" : "s"}`;
  const named = (g: GraphGroup, link?: () => void): Node[] => {
    // A written title is the part's name here as in the overview,
    // set apart from the caption that names real members.
    const hold = link ? el("a") : el("span");
    if (link) {
      hold.title = "Back to this group's groups";
      hold.addEventListener("click", link);
    }
    if (g.title) {
      hold.append(el("i", "crumb-title", g.title.text), document.createTextNode(" "));
      hold.appendChild(el("span", "crumb-caption", g.caption));
    } else hold.appendChild(link ? document.createTextNode(g.caption) : el("b", "", g.caption));
    return [hold];
  };
  if (opened || partGroups) {
    const crumb = el("div", "crumb");
    const back = el("a", "", anchorName);
    back.title = "Back to the overview";
    back.addEventListener("click", () => go({ view: "groups" }));
    crumb.append(back, document.createTextNode(" › "));
    if (enclosing) {
      // Inside a part: its name is the way back to its own groups.
      const toPart = (): void => go({ part: enclosing.part, part_kind: "group", view: "groups" });
      crumb.append(...named(enclosing, opened ? toPart : undefined));
      if (opened) crumb.append(document.createTextNode(" › "));
    }
    if (opened) {
      crumb.append(...named(opened));
      // The count the part's line carried in the overview.
      const shared = opened.particle_count ?? 0;
      crumb.appendChild(
        el(
          "span",
          "crumb-count",
          ` · ${plural(opened.member_count, "subject")}` +
            ` · ${plural(shared, "particle")} shared with ${anchorName}`,
        ),
      );
    } else if (enclosing) {
      // What the engine read to open this part as its groups.
      // Parts that are all groups are counted as groups (ruling 11).
      const inside = data.groups ?? [];
      const word = inside.every((g) => g.kind === "group") ? "group" : "part";
      crumb.appendChild(
        el(
          "span",
          "crumb-count",
          ` · ${plural(enclosing.member_count, "subject")} in ${plural(inside.length, word)}` +
            ` · ${plural(enclosing.member_links ?? 0, "line")} among them, ` +
            `${enclosing.cross_group_links ?? 0} between groups`,
        ),
      );
    }
    bar.appendChild(crumb);
  }
  const seg = el("div", "seg");
  const tab = (label: string, on: boolean, title: string, click: () => void): void => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = `seg-btn${on ? " on" : ""}`;
    b.textContent = label;
    b.title = title;
    if (!on) b.addEventListener("click", click);
    seg.appendChild(b);
  };
  // A group part with a line between two groups inside it has groups of its
  // own to show, and the control is then the part's.
  const own =
    partGroups && enclosing
      ? enclosing
      : opened && !enclosing && opened.kind === "group" && (opened.cross_group_links ?? 0) > 0
        ? opened
        : undefined;
  if (own) {
    const at = { part: own.part, part_kind: "group" as const };
    tab("Groups", partGroups, "This group's own groups, each counted and captioned", () =>
      go({ ...at, view: "groups" }),
    );
    tab("Subjects", !partGroups, "Every subject of this group and the lines among them", () =>
      go({ ...at, view: "subjects" }),
    );
  } else if (!(opened && enclosing)) {
    // A part of a part has one view, and the bar's names are the way back.
    const onGroups = data.view === "groups";
    tab("Groups", onGroups, "Every neighbour counted in a captioned part", () =>
      go({ view: "groups" }),
    );
    tab(
      "Subjects",
      !onGroups && !opened,
      "The neighbourhood's subjects, cut to the node cap",
      () => go({ view: "subjects" }),
    );
  }
  if (seg.childElementCount) bar.appendChild(seg);
  return bar.childElementCount ? bar : null;
}

// ---------------------------------------------------------------------------
// Small DOM helpers
// ---------------------------------------------------------------------------

function el(tag: string, cls?: string, text?: string): HTMLElement {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function banner(cls: "error" | "info", text: string): HTMLElement {
  const b = el("div", `banner ${cls}`);
  b.textContent = text;
  return b;
}

/**
 * An error banner whose subject ids are clickable. The engine's
 * unknown-subject error suggests candidates as "Name (uuid)"; forcing the
 * operator to copy-paste a uuid into the form defeats the suggestion. Each
 * uuid navigates the browse route to that subject (preserving the current
 * hops/history/as_of params). Built from text nodes — never innerHTML; the
 * message can quote store-controlled subject names.
 */
function subjectLinkifiedBanner(
  cls: "error" | "info",
  text: string,
  p: GraphParams,
): HTMLElement {
  const b = el("div", `banner ${cls}`);
  const uuidRe = /[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/gi;
  let last = 0;
  for (const m of text.matchAll(uuidRe)) {
    b.appendChild(document.createTextNode(text.slice(last, m.index)));
    const id = m[0];
    const a = el("a", "subject-link", id);
    a.addEventListener("click", () =>
      navigate("browse", hashParams({ ...p, subject_id: id, scope: "subject", q: undefined })),
    );
    b.appendChild(a);
    last = (m.index ?? 0) + id.length;
  }
  b.appendChild(document.createTextNode(text.slice(last)));
  return b;
}

function fieldInput(parent: HTMLElement, label: string, value: string): HTMLInputElement {
  const wrap = el("div", "field");
  const l = el("label", "", label);
  const input = document.createElement("input");
  input.type = "text";
  input.value = value;
  wrap.append(l, input);
  parent.appendChild(wrap);
  return input;
}

function button(parent: HTMLElement, label: string, onClick: () => void): HTMLButtonElement {
  const row = el("div", "btn-row");
  const btn = document.createElement("button");
  btn.className = "btn primary";
  btn.textContent = label;
  btn.onclick = onClick;
  row.appendChild(btn);
  parent.appendChild(row);
  return btn;
}
