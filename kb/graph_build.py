"""Part 5 — Build a knowledge graph in three layers.

  (a) deterministic  free, exact, from crawl metadata (no LLM):
        Page -IN_SECTION-> Section        Page -NEXT-> Page        Page -LINKS_TO-> Page
        Page -MENTIONS-> Symbol           Symbol -MEMBER_OF-> Object (Chart.load -> Chart)
  (b) llm            ontology-constrained triple extraction, one call per page (strong model):
        only ENTITY_TYPES and RELATIONS below are accepted; every triple must carry an evidence
        quote that really occurs in the page (cheap anti-hallucination check)
  (c) derived        computed from (a)+(b): Entity -MENTIONED_IN-> Page, Page -RELATED-> Page
  (stretch) similar  Entity -SIMILAR_TO-> Entity of the same type that co-occur on the same pages

    python -m kb.graph_build --no-llm      # layer (a) only, instant
    python -m kb.graph_build               # all layers (~110 strong calls, cached)

Outputs: out/graph.json (node-link), out/graph.graphml (Gephi/yEd), out/triples.jsonl.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict

import networkx as nx

from . import config, llm
from .crawl import load_pages

ENTITY_TYPES = ["Feature", "Method", "Option", "Event", "Library", "Mode", "Component", "Value"]
RELATIONS = {
    "REQUIRES": "X needs Y to work (dependency, prerequisite, call order)",
    "CONFIGURED_BY": "X is controlled or enabled by option/method Y",
    "DEFAULT_IS": "the default value or behaviour of X is Y",
    "ALTERNATIVE_TO": "Y can be used instead of X",
    "REPLACED_BY": "X was removed or deprecated and Y replaces it",
    "INCOMPATIBLE_WITH": "X does not work together with Y, or is ignored while Y is active",
    "IGNORES": "X does not take Y into account",
    "PART_OF": "X is a sub-feature or component of Y",
}
TRIPLE_FILE = config.OUT / "triples.jsonl"

EXTRACT_SYSTEM = f"""You extract a knowledge graph from one page of the Graph Nexus JavaScript SDK docs.
Allowed entity types: {", ".join(ENTITY_TYPES)}.
Allowed relations (use ONLY these):
{chr(10).join(f"- {r}: {d}" for r, d in RELATIONS.items())}
Reply with a JSON array and nothing else. Each item:
{{"head": "...", "head_type": "...", "relation": "...", "tail": "...", "tail_type": "...",
  "evidence": "<verbatim quote from the page, at most 25 words>"}}
Rules: at most 12 triples, most important first. Use canonical names: API calls as written in the
docs without parentheses (chart.layout, GraphNexus.mode), options by name (selfLinks), features by
their page name (map mode, 3D view, PDF export). Skip anything not stated on the page."""


# -------------------------------------------------------------------- helpers
def canon(name: str) -> str:
    """Normalise an entity name to a node id: 'Chart.layout()' -> 'chart.layout'."""
    name = re.sub(r"[`'\"]", "", name).strip()
    name = re.sub(r"\(.*?\)$", "", name).strip()
    return re.sub(r"\s+", " ", name).lower()


def evidence_ok(evidence: str, page_text: str, min_overlap: float = 0.7) -> bool:
    """True if the quote really comes from the page: exact substring (whitespace/case-insensitive)
    or at least `min_overlap` of its words appear in the page."""
    norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
    ev, page = norm(evidence), norm(page_text)
    if len(ev) < 8:
        return False
    if ev in page:
        return True
    words = re.findall(r"[a-z0-9.]+", ev)
    page_words = set(re.findall(r"[a-z0-9.]+", page))
    return bool(words) and sum(w in page_words for w in words) / len(words) >= min_overlap


# ------------------------------------------------------------------ (a) layer
def deterministic_layer(g: nx.MultiDiGraph, pages: list[dict]) -> None:
    """Add Page, Section, Symbol and Object nodes and the five deterministic edge types.

    Node ids: "page:<slug>", "section:<name>", "sym:<Chart.load>", "obj:<Chart>".
    Node attributes: type (Page/Section/Symbol/Object), label; pages also get title and section.
    Edge attributes: relation, layer="deterministic", source=<page slug or "api">.
    Only add NEXT / LINKS_TO edges to pages that exist in `pages`.
    """
    slugs = {p["slug"] for p in pages}

    def edge(u: str, v: str, relation: str, source: str) -> None:
        if not any(d.get("relation") == relation for d in (g.get_edge_data(u, v) or {}).values()):
            g.add_edge(u, v, relation=relation, layer="deterministic", source=source)

    for p in pages:
        slug, section = p["slug"], p.get("section") or "unknown"
        pid, sid = f"page:{slug}", f"section:{section}"
        g.add_node(pid, type="Page", label=p.get("title") or slug, title=p.get("title", ""), section=section)
        if sid not in g:
            g.add_node(sid, type="Section", label=section)
        edge(pid, sid, "IN_SECTION", slug)

    for p in pages:
        slug = p["slug"]
        pid = f"page:{slug}"
        nxt = p.get("next") or ""
        if nxt in slugs and nxt != slug:
            edge(pid, f"page:{nxt}", "NEXT", slug)
        for link in dict.fromkeys(p.get("links") or []):
            if link in slugs and link != slug:
                edge(pid, f"page:{link}", "LINKS_TO", slug)
        for sym in dict.fromkeys(p.get("symbols") or []):
            sym = str(sym).strip()
            if not sym:
                continue
            sid = f"sym:{sym}"
            if sid not in g:
                g.add_node(sid, type="Symbol", label=sym)
            edge(pid, sid, "MENTIONS", slug)
            if "." in sym:
                obj = sym.split(".", 1)[0]
                oid = f"obj:{obj}"
                if oid not in g:
                    g.add_node(oid, type="Object", label=obj)
                edge(sid, oid, "MEMBER_OF", "api")


# ------------------------------------------------------------------ (b) layer
def extract_triples(page: dict) -> list[dict]:
    """Call the strong model with EXTRACT_SYSTEM on one page and return only VALID triples:
    relation in RELATIONS, non-empty head/tail, evidence_ok(...) True. Unknown types become
    "Feature". Add "source": page slug to every triple."""
    text = page.get("markdown", "")
    prompt = (f"Title: {page.get('title', '')}\nSlug: {page['slug']}\nSection: {page.get('section', '')}\n\n"
              f"Page:\n{text[:8000]}")
    raw = llm.parse_json(llm.chat(prompt, system=EXTRACT_SYSTEM, tier="strong", max_tokens=2000), default=[])
    if isinstance(raw, dict):                       # e.g. {"triples": [...]}
        raw = next((v for v in raw.values() if isinstance(v, list)), [])
    if not isinstance(raw, list):
        return []

    out, seen = [], set()
    page_text = f"{page.get('title', '')}\n{text}"
    for t in raw:
        if not isinstance(t, dict):
            continue
        head, tail = str(t.get("head") or "").strip(), str(t.get("tail") or "").strip()
        relation = str(t.get("relation") or "").strip().upper().replace(" ", "_")
        evidence = str(t.get("evidence") or "").strip()
        if not head or not tail or relation not in RELATIONS or not canon(head) or not canon(tail):
            continue
        if not evidence_ok(evidence, page_text):
            continue
        head_type = str(t.get("head_type") or "").strip()
        tail_type = str(t.get("tail_type") or "").strip()
        key = (canon(head), relation, canon(tail))
        if key in seen:
            continue
        seen.add(key)
        out.append({"head": head, "head_type": head_type if head_type in ENTITY_TYPES else "Feature",
                    "relation": relation, "tail": tail,
                    "tail_type": tail_type if tail_type in ENTITY_TYPES else "Feature",
                    "evidence": evidence, "source": page["slug"]})
    return out


def llm_layer(g: nx.MultiDiGraph, pages: list[dict]) -> list[dict]:
    cached: dict[str, list] = {}
    if TRIPLE_FILE.exists():
        for line in TRIPLE_FILE.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            cached.setdefault(row["source"], []).append(row)
        done = set(json.loads((config.OUT / "triples_done.json").read_text(encoding="utf-8"))) \
            if (config.OUT / "triples_done.json").exists() else set(cached)
    else:
        done = set()
    todo = [p for p in pages if p["slug"] not in done]
    if todo:
        print(f"  extracting triples from {len(todo)} pages with {config.WORKERS} workers ...")
        with TRIPLE_FILE.open("a", encoding="utf-8") as f:
            for page, triples in zip(todo, llm.imap(extract_triples, todo)):
                cached[page["slug"]] = triples
                done.add(page["slug"])
                for t in triples:
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")
        (config.OUT / "triples_done.json").write_text(json.dumps(sorted(done)), encoding="utf-8")
    symbols = {canon(d["label"]): n for n, d in g.nodes(data=True) if d.get("type") == "Symbol"}
    triples = [t for p in pages for t in cached.get(p["slug"], [])]
    for t in triples:
        ids = []
        for name, typ in ((t["head"], t["head_type"]), (t["tail"], t["tail_type"])):
            key = canon(name)
            node = symbols.get(key) or f"ent:{key}"     # reuse the API symbol node when names match
            if node not in g:
                g.add_node(node, type=typ, label=name)
            ids.append(node)
        g.add_edge(ids[0], ids[1], relation=t["relation"], layer="llm", source=t["source"], evidence=t["evidence"])
    return triples


# ------------------------------------------------------------------ (c) layer
def derived_layer(g: nx.MultiDiGraph, min_shared: int = 2) -> None:
    """Add computed edges:
      * Entity -MENTIONED_IN-> Page for every llm-layer edge (both endpoints -> page:<source>),
        once per (entity, page) pair.
      * Page -RELATED-> Page (both directions) when two pages share >= min_shared Symbol/Entity
        neighbours; attribute weight = number shared.
    Use layer="derived".
    """
    # 1) MENTIONED_IN: both endpoints of every llm edge -> the page it was extracted from
    pairs = set()
    for u, v, d in list(g.edges(data=True)):
        if d.get("layer") != "llm":
            continue
        page = f"page:{d.get('source')}"
        if page not in g:
            continue
        for n in (u, v):
            if not n.startswith("page:"):
                pairs.add((n, page))
    for n, page in sorted(pairs):
        g.add_edge(n, page, relation="MENTIONED_IN", layer="derived", source=page[len("page:"):])

    # 2) concepts per page: MENTIONS targets  ∪  MENTIONED_IN sources
    concepts: dict[str, set[str]] = defaultdict(set)
    for u, v, d in g.edges(data=True):
        if d.get("relation") == "MENTIONS" and u.startswith("page:"):
            concepts[u].add(v)
        elif d.get("relation") == "MENTIONED_IN" and v.startswith("page:"):
            concepts[v].add(u)

    # 3) RELATED when two pages share >= min_shared concepts
    pages = sorted(concepts)
    for i, a in enumerate(pages):
        for b in pages[i + 1:]:
            w = len(concepts[a] & concepts[b])
            if w >= min_shared:
                g.add_edge(a, b, relation="RELATED", layer="derived", weight=w, source="derived")
                g.add_edge(b, a, relation="RELATED", layer="derived", weight=w, source="derived")


# --------------------------------------------------------- stretch: similar layer
def similar_layer(g: nx.MultiDiGraph, min_jaccard: float = 0.5, min_pages: int = 3) -> int:
    """Stretch goal (not graded by tests): Entity -SIMILAR_TO-> Entity, both directions.

    Two Symbol/Entity nodes of the SAME type are similar when they appear on overlapping sets of
    pages: Jaccard(pages(a), pages(b)) >= min_jaccard, and each appears on >= min_pages pages.
    pages(x) = sources of MENTIONS edges into x  ∪  targets of MENTIONED_IN edges out of x.
    Edge attributes: relation="SIMILAR_TO", layer="similar", weight=round(jaccard, 2), source="similar".
    Returns the number of similar pairs (each pair adds two edges).
    Only runs with `python -m kb.graph_build --similar`, so the default graph stays unchanged.
    """
    pages_of: dict[str, set[str]] = defaultdict(set)
    for u, v, d in g.edges(data=True):
        if d.get("relation") == "MENTIONS":
            pages_of[v].add(u)
        elif d.get("relation") == "MENTIONED_IN":
            pages_of[u].add(v)

    by_type: dict[str, list[str]] = defaultdict(list)
    for n, ps in pages_of.items():
        typ = g.nodes[n].get("type")
        if typ in ("Page", "Section", "Object") or len(ps) < min_pages:
            continue
        by_type[typ].append(n)

    count = 0
    for typ, nodes in by_type.items():
        nodes.sort()
        for i, a in enumerate(nodes):
            for b in nodes[i + 1:]:
                pa, pb = pages_of[a], pages_of[b]
                jac = len(pa & pb) / len(pa | pb)
                if jac >= min_jaccard:
                    w = round(jac, 2)
                    g.add_edge(a, b, relation="SIMILAR_TO", layer="similar", weight=w, source="similar")
                    g.add_edge(b, a, relation="SIMILAR_TO", layer="similar", weight=w, source="similar")
                    count += 1
    return count


# ------------------------------------------------------------------- build
def build(use_llm: bool = True, limit: int | None = None,
          similar: bool = False) -> tuple[nx.MultiDiGraph, dict]:
    pages = load_pages()[:limit] if limit else load_pages()
    g = nx.MultiDiGraph()
    llm.reset_usage()
    deterministic_layer(g, pages)
    if use_llm:
        llm_layer(g, pages)
    derived_layer(g)
    if similar:
        similar_layer(g)
    u = llm.reset_usage()
    save(g)
    stats = {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
             "node_types": dict(Counter(d.get("type") for _, d in g.nodes(data=True)).most_common()),
             "relations": dict(Counter(d["relation"] for *_, d in g.edges(data=True)).most_common()),
             "calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "llm_seconds": round(u.seconds, 1), "cost_usd": round(u.cost_usd(), 4)}
    if use_llm and not limit:
        from .compile_wiki import _save_index_cost
        if not u.calls:                     # every triple came from out/triples.jsonl: keep the cost that
            prev = _load_index_costs().get("graph", {})          # was paid when they were extracted
            stats.update({k: prev[k] for k in ("calls", "input_tokens", "output_tokens", "llm_seconds", "cost_usd")
                          if k in prev})
        _save_index_cost("graph", stats)
    if limit:
        print(f"  WARNING: out/graph.json now holds only {len(pages)} pages (smoke test, cost not recorded). "
              "Run `python -m kb.graph_build` without --limit before graph_rag or the benchmark.")
    return g, stats


def _load_index_costs() -> dict:
    path = config.OUT / "index_costs.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# node-link JSON names the edge endpoints "source"/"target" by default, which would overwrite the
# edge attribute source=<page slug> on save and drop it on load. Store the endpoints under other keys.
_ENDPOINTS = {"source": "from", "target": "to"}


def save(g: nx.MultiDiGraph) -> None:
    data = nx.node_link_data(g, edges="edges", **_ENDPOINTS)
    (config.OUT / "graph.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    flat = nx.MultiDiGraph()
    for n, d in g.nodes(data=True):
        flat.add_node(n, **{k: str(v) for k, v in d.items()})
    for u, v, d in g.edges(data=True):
        flat.add_edge(u, v, **{k: str(v_) for k, v_ in d.items()})
    nx.write_graphml(flat, config.OUT / "graph.graphml")


def load() -> nx.MultiDiGraph:
    path = config.OUT / "graph.json"
    if not path.exists():
        raise SystemExit("out/graph.json missing: run `python -m kb.graph_build` first")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["edges"] and "from" not in data["edges"][0]:
        raise SystemExit("out/graph.json uses the old format, which lost each edge's source page: rerun "
                         "`python -m kb.graph_build` (extracted triples are cached, so no new LLM calls)")
    return nx.node_link_graph(data, directed=True, multigraph=True, edges="edges", **_ENDPOINTS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="deterministic + derived layers only")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--similar", action="store_true", help="stretch: add SIMILAR_TO edges")
    args = ap.parse_args()
    _, stats = build(use_llm=not args.no_llm, limit=args.limit, similar=args.similar)
    print(json.dumps(stats, indent=2))
