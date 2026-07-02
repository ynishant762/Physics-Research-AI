"""In-memory physics ontology graph (Phase 22)."""

from __future__ import annotations

import uuid
from collections import deque
from typing import Any, Dict, List, Optional, Set

from loguru import logger

from ontology.models import NodeType, OntologyNode, OntologyRelation, RelationType


class PhysicsOntology:
    """In-memory directed graph ontology for physics concepts."""

    def __init__(self) -> None:
        self._nodes: Dict[str, OntologyNode] = {}
        self._relations: List[OntologyRelation] = []
        self._out_edges: Dict[str, List[OntologyRelation]] = {}
        self._in_edges: Dict[str, List[OntologyRelation]] = {}

    def add_node(self, node: OntologyNode) -> None:
        self._nodes[node.node_id] = node
        self._out_edges.setdefault(node.node_id, [])
        self._in_edges.setdefault(node.node_id, [])

    def add_relation(self, relation: OntologyRelation) -> None:
        self._relations.append(relation)
        self._out_edges.setdefault(relation.source_id, []).append(relation)
        self._in_edges.setdefault(relation.target_id, []).append(relation)

    def get_node(self, node_id: str) -> Optional[OntologyNode]:
        return self._nodes.get(node_id)

    def search(
        self,
        query: str,
        node_type: Optional[NodeType] = None,
        limit: int = 20,
    ) -> List[OntologyNode]:
        ql = query.lower()
        results = []
        for node in self._nodes.values():
            if node_type and node.node_type != node_type:
                continue
            if (ql in node.name.lower()
                    or ql in node.description.lower()
                    or any(ql in a.lower() for a in node.aliases)):
                results.append(node)
        return results[:limit]

    def get_relations(
        self,
        node_id: str,
        relation_type: Optional[RelationType] = None,
    ) -> List[OntologyRelation]:
        out = self._out_edges.get(node_id, [])
        inc = self._in_edges.get(node_id, [])
        combined = out + inc
        if relation_type:
            combined = [r for r in combined if r.relation_type == relation_type]
        return combined

    def get_path(self, source_id: str, target_id: str) -> Optional[List[str]]:
        """BFS shortest path between two nodes. Returns list of node_ids."""
        if source_id not in self._nodes or target_id not in self._nodes:
            return None
        if source_id == target_id:
            return [source_id]
        visited: Set[str] = {source_id}
        queue: deque = deque([[source_id]])
        while queue:
            path = queue.popleft()
            current = path[-1]
            neighbors = {r.target_id for r in self._out_edges.get(current, [])} | \
                        {r.source_id for r in self._in_edges.get(current, [])}
            for nb in neighbors:
                if nb not in visited:
                    new_path = path + [nb]
                    if nb == target_id:
                        return new_path
                    visited.add(nb)
                    queue.append(new_path)
        return None

    def get_neighborhood(self, node_id: str, depth: int = 1) -> Dict[str, Any]:
        """Return subgraph up to `depth` hops from node_id."""
        if node_id not in self._nodes:
            return {"nodes": [], "relations": []}
        visited_nodes: Set[str] = {node_id}
        frontier = {node_id}
        for _ in range(depth):
            next_frontier: Set[str] = set()
            for nid in frontier:
                for r in self._out_edges.get(nid, []):
                    next_frontier.add(r.target_id)
                for r in self._in_edges.get(nid, []):
                    next_frontier.add(r.source_id)
            visited_nodes |= next_frontier
            frontier = next_frontier - visited_nodes | next_frontier
        visited_nodes.discard(None)

        rel_set: Set[str] = set()
        included_relations = []
        for r in self._relations:
            if r.source_id in visited_nodes and r.target_id in visited_nodes:
                if r.relation_id not in rel_set:
                    included_relations.append(r)
                    rel_set.add(r.relation_id)

        return {
            "center": node_id,
            "depth": depth,
            "nodes": [self._nodes[n].to_dict() for n in visited_nodes if n in self._nodes],
            "relations": [r.to_dict() for r in included_relations],
        }

    def stats(self) -> Dict[str, Any]:
        type_counts: Dict[str, int] = {}
        for n in self._nodes.values():
            k = n.node_type.value
            type_counts[k] = type_counts.get(k, 0) + 1
        rel_counts: Dict[str, int] = {}
        for r in self._relations:
            k = r.relation_type.value
            rel_counts[k] = rel_counts.get(k, 0) + 1
        return {
            "total_nodes": len(self._nodes),
            "total_relations": len(self._relations),
            "by_node_type": type_counts,
            "by_relation_type": rel_counts,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": [n.to_dict() for n in self._nodes.values()],
            "relations": [r.to_dict() for r in self._relations],
            **self.stats(),
        }


_ontology: Optional[PhysicsOntology] = None


def get_ontology() -> PhysicsOntology:
    global _ontology
    if _ontology is None:
        _ontology = PhysicsOntology()
        from ontology.seed import seed_ontology
        seed_ontology(_ontology)
    return _ontology
