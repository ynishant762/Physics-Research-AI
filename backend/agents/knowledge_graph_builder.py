"""Knowledge Graph Builder agent.

Converts physics content (papers, derivations, simulation outputs) into a
typed, validated knowledge graph persisted via db.kg_store.
"""

import json
import uuid
from datetime import datetime, timezone
from typing import Optional

from loguru import logger

from utils.llm import ollama_chat
import db.kg_store as kg_store

# ── Closed-vocabulary constants ───────────────────────────────────────────────

_NODE_TYPES = {
    "Axiom", "Theory", "Model", "Equation", "Concept", "Phenomenon",
    "Experiment", "Paper", "Method", "Constant", "Hypothesis",
}

_EDGE_RELATIONS = {
    "derives_from", "requires", "generalizes", "special_case_of",
    "applies_to", "predicts", "measured_by", "supports", "contradicts",
    "analogous_to", "cites", "extends",
}

# ── System prompt ─────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are the Knowledge Graph Architect for PhysicsAI. Your job is to convert
physics content (papers, derivations, hypotheses, simulation outputs) into a
structured graph. You do NOT summarize prose into paragraphs — you decompose
it into typed nodes and typed, justified edges.

## Hard constraints

1. CLOSED VOCABULARY ONLY. Node `type` and edge `relation` must come from the
   controlled lists below. Never invent a new type inline — if content doesn't
   fit, use the closest existing type and note the mismatch in `summary`.

2. EVERY EDGE NEEDS A RATIONALE. A bare `A --derives_from--> B` is not enough.
   Write one sentence explaining *why* the link exists. If you can't write
   that sentence, the edge shouldn't exist.

3. LABELS ARE SHORT, SUMMARIES ARE NOT. `label` ≤ 6 words (this is what
   renders on the node in the graph view). `summary` is 1–3 sentences of
   actual explanation. Never put the explanation in the label.

4. HIERARCHY BEFORE CROSS-LINKS. Build the vertical structure first
   (axiom → theory → model → application → experimental result) before adding
   lateral edges (contradicts, generalizes, analogous_to).

5. FAN-OUT LIMIT. No node should have more than 7 direct child edges. If a
   concept genuinely branches into 15 things, introduce an intermediate
   grouping node (type: Concept) rather than fanning out directly.

6. EVERY NODE IS TRACEABLE. `source_refs` must point to a paper ID, DOI,
   internal derivation ID, or simulation run ID. Never fabricate a citation.
   If a node is your own inference, set source_refs to ["kg-builder"].

7. EQUATIONS LIVE IN THEIR OWN FIELD. Never embed LaTeX inside `label` or
   `summary`. Put it in `equations[]` as raw KaTeX-renderable strings.

## Node types (closed set)
Axiom, Theory, Model, Equation, Concept, Phenomenon, Experiment, Paper, Method, Constant, Hypothesis

## Edge relations (closed set)
derives_from, requires, generalizes, special_case_of, applies_to, predicts,
measured_by, supports, contradicts, analogous_to, cites, extends

## Output format
Return ONLY valid JSON:
{
  "graph_meta": {
    "domain": "string",
    "root_nodes": ["node_id"],
    "created_by": "kg-builder",
    "last_updated": "ISO 8601",
    "node_count": int,
    "edge_count": int
  },
  "nodes": [
    {
      "id": "kebab-case-unique-id",
      "type": "one of the closed set",
      "label": "≤6 words",
      "summary": "1-3 sentences",
      "domain": "sub-field",
      "equations": ["\\LaTeX string"],
      "tags": ["keyword"],
      "confidence": 0.0-1.0,
      "source_refs": ["doi/id"],
      "cluster_hint": "optional grouping label"
    }
  ],
  "edges": [
    {
      "id": "unique-id",
      "source": "node_id",
      "target": "node_id",
      "relation": "one of the closed set",
      "rationale": "one sentence",
      "weight": 0.0-1.0
    }
  ]
}\
"""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _strip_fences(text: str) -> str:
    """Remove markdown code fences (```json ... ```) if present."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        # Drop the opening fence line
        lines = lines[1:]
        # Drop the closing fence line if present
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped


def _validate_graph(raw: dict, source_ref: str) -> dict:
    """
    Validate and clean a raw graph dict produced by the LLM.

    - Drops nodes whose `type` is not in _NODE_TYPES.
    - Ensures every node has `id` and `source_refs`.
    - Drops edges whose `relation` is not in _EDGE_RELATIONS.
    - Drops edges where source or target node id is not in the valid node set.
    - Normalises edge keys: accepts both "source"/"target" and
      "source_id"/"target_id".
    """
    raw_nodes: list = raw.get("nodes", [])
    raw_edges: list = raw.get("edges", [])

    valid_nodes = []
    for node in raw_nodes:
        if not isinstance(node, dict):
            continue
        # Ensure valid type
        if node.get("type") not in _NODE_TYPES:
            logger.warning(
                f"[kg-builder] Dropping node with invalid type '{node.get('type')}' "
                f"(id={node.get('id', '?')})"
            )
            continue
        # Ensure id
        if not node.get("id"):
            node["id"] = str(uuid.uuid4())[:12]
        # Ensure source_refs
        if not node.get("source_refs"):
            node["source_refs"] = [source_ref]
        valid_nodes.append(node)

    valid_ids = {n["id"] for n in valid_nodes}

    valid_edges = []
    for edge in raw_edges:
        if not isinstance(edge, dict):
            continue
        if edge.get("relation") not in _EDGE_RELATIONS:
            logger.warning(
                f"[kg-builder] Dropping edge with invalid relation '{edge.get('relation')}'"
            )
            continue
        # Normalise source/target keys
        src = edge.get("source") or edge.get("source_id", "")
        tgt = edge.get("target") or edge.get("target_id", "")
        if src not in valid_ids or tgt not in valid_ids:
            logger.warning(
                f"[kg-builder] Dropping edge '{src}' -> '{tgt}': endpoint(s) not in node set"
            )
            continue
        # Normalise to source_id / target_id for the store
        edge["source_id"] = src
        edge["target_id"] = tgt
        valid_edges.append(edge)

    # Update graph_meta counts
    meta: dict = raw.get("graph_meta", {})
    meta["node_count"] = len(valid_nodes)
    meta["edge_count"] = len(valid_edges)
    meta["last_updated"] = datetime.now(timezone.utc).isoformat()
    meta.setdefault("created_by", "kg-builder")

    return {"graph_meta": meta, "nodes": valid_nodes, "edges": valid_edges}


# ── Agent class ───────────────────────────────────────────────────────────────

class KnowledgeGraphBuilder:
    """Builds and persists a typed physics knowledge graph via an LLM."""

    async def build(
        self,
        text: str,
        source_ref: str = "unknown",
        domain: str = "",
    ) -> dict:
        """
        Convert physics content into a knowledge graph fragment and persist it.

        Parameters
        ----------
        text:       Raw physics content (paper text, derivation, hypothesis …).
        source_ref: DOI, arXiv ID, or internal ID used as the default source_refs value.
        domain:     Optional sub-field hint passed back in graph_meta.

        Returns
        -------
        The validated graph dict (graph_meta, nodes, edges).
        """
        prompt = (
            f"Convert this physics content into the knowledge graph schema:\n\n"
            f"{text[:3000]}"
        )

        logger.info(f"[kg-builder] Building graph for source_ref='{source_ref}' domain='{domain}'")

        raw_response = await ollama_chat(
            prompt=prompt,
            system=_SYSTEM_PROMPT,
            temperature=0.15,
            task_type="extraction",
        )

        # Parse
        try:
            cleaned = _strip_fences(raw_response)
            raw_graph = json.loads(cleaned)
        except (json.JSONDecodeError, ValueError) as exc:
            logger.error(f"[kg-builder] LLM returned non-JSON: {exc}\nRaw: {raw_response[:300]}")
            return {"graph_meta": {}, "nodes": [], "edges": []}

        # Validate
        graph = _validate_graph(raw_graph, source_ref)

        # Inject domain into graph_meta if caller provided one
        if domain and not graph["graph_meta"].get("domain"):
            graph["graph_meta"]["domain"] = domain

        # Persist
        for node in graph["nodes"]:
            if domain and not node.get("domain"):
                node["domain"] = domain
            try:
                await kg_store.upsert_node(node)
            except Exception as exc:
                logger.error(f"[kg-builder] Failed to upsert node '{node.get('id')}': {exc}")

        for edge in graph["edges"]:
            try:
                await kg_store.upsert_edge(edge)
            except Exception as exc:
                logger.error(f"[kg-builder] Failed to upsert edge '{edge.get('id')}': {exc}")

        logger.info(
            f"[kg-builder] Persisted {len(graph['nodes'])} nodes, "
            f"{len(graph['edges'])} edges for source_ref='{source_ref}'"
        )
        return graph

    async def build_from_paper_id(
        self,
        paper_id: str,
        abstract: str,
        title: str = "",
    ) -> dict:
        """
        Convenience wrapper that builds a graph fragment from a paper's
        title + abstract, using the paper_id as the source reference.
        """
        text = f"{title}\n\n{abstract}" if title else abstract
        return await self.build(text=text, source_ref=paper_id)


# ── Module-level singleton ─────────────────────────────────────────────────────

_builder: Optional[KnowledgeGraphBuilder] = None


def get_kg_builder() -> KnowledgeGraphBuilder:
    """Return the module-level KnowledgeGraphBuilder singleton."""
    global _builder
    if _builder is None:
        _builder = KnowledgeGraphBuilder()
    return _builder
