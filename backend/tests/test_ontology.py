"""Tests for Phase 22 — Physics Ontology."""

import pytest

from ontology.models import NodeType, OntologyNode, OntologyRelation, RelationType
from ontology.ontology import PhysicsOntology, get_ontology
from ontology.seed import seed_ontology


# ──────────────────────────────────────────────
# NodeType / RelationType enums
# ──────────────────────────────────────────────

class TestEnums:
    def test_node_types(self):
        expected = [
            "THEORY", "EQUATION", "EXPERIMENT", "CONSTANT", "PARTICLE",
            "ASTRONOMICAL_OBJECT", "MATHEMATICAL_CONCEPT", "PHENOMENON", "FIELD",
        ]
        for name in expected:
            assert hasattr(NodeType, name)

    def test_relation_types(self):
        expected = [
            "DERIVES_FROM", "CONTRADICTS", "EXTENDS", "PROVES", "APPROXIMATES",
            "MEASURES", "VALIDATED_BY", "RELATED_TO", "PART_OF", "DISCOVERED_BY",
        ]
        for name in expected:
            assert hasattr(RelationType, name)


# ──────────────────────────────────────────────
# PhysicsOntology (fresh, unseeded)
# ──────────────────────────────────────────────

class TestPhysicsOntologyBasic:
    def setup_method(self):
        self.onto = PhysicsOntology()

    def test_add_node(self):
        self.onto.add_node(OntologyNode(
            node_id="qm-001", name="Quantum Mechanics",
            node_type=NodeType.THEORY, description="QM theory",
        ))
        node = self.onto.get_node("qm-001")
        assert node is not None
        assert node.name == "Quantum Mechanics"

    def test_add_duplicate_node_ignored(self):
        n = OntologyNode(node_id="n-1", name="X", node_type=NodeType.THEORY)
        self.onto.add_node(n)
        self.onto.add_node(n)
        assert self.onto.get_node("n-1") is not None

    def test_add_relation(self):
        self.onto.add_node(OntologyNode(node_id="a", name="A", node_type=NodeType.THEORY))
        self.onto.add_node(OntologyNode(node_id="b", name="B", node_type=NodeType.THEORY))
        self.onto.add_relation(OntologyRelation(
            relation_id="r-1", source_id="a", target_id="b",
            relation_type=RelationType.RELATED_TO,
        ))
        rels = self.onto.get_relations("a")
        assert any(r.target_id == "b" for r in rels)

    def test_search_by_label(self):
        self.onto.add_node(OntologyNode(node_id="s-1", name="Special Relativity", node_type=NodeType.THEORY))
        results = self.onto.search("Special Relativity")
        assert any(n.node_id == "s-1" for n in results)

    def test_search_case_insensitive(self):
        self.onto.add_node(OntologyNode(node_id="s-2", name="General Relativity", node_type=NodeType.THEORY))
        results = self.onto.search("general relativity")
        assert any(n.node_id == "s-2" for n in results)

    def test_search_by_node_type(self):
        self.onto.add_node(OntologyNode(node_id="eq-1", name="Schrodinger equation", node_type=NodeType.EQUATION))
        results = self.onto.search("Schrodinger", node_type=NodeType.EQUATION)
        assert any(n.node_id == "eq-1" for n in results)
        results_wrong_type = self.onto.search("Schrodinger", node_type=NodeType.THEORY)
        assert not any(n.node_id == "eq-1" for n in results_wrong_type)

    def test_get_path_direct(self):
        self.onto.add_node(OntologyNode(node_id="x", name="X", node_type=NodeType.THEORY))
        self.onto.add_node(OntologyNode(node_id="y", name="Y", node_type=NodeType.THEORY))
        self.onto.add_relation(OntologyRelation(
            relation_id="r-xy", source_id="x", target_id="y",
            relation_type=RelationType.DERIVES_FROM,
        ))
        path = self.onto.get_path("x", "y")
        assert path is not None
        assert "x" in path and "y" in path

    def test_get_path_no_path(self):
        self.onto.add_node(OntologyNode(node_id="p", name="P", node_type=NodeType.THEORY))
        self.onto.add_node(OntologyNode(node_id="q", name="Q", node_type=NodeType.THEORY))
        path = self.onto.get_path("p", "q")
        assert path is None

    def test_get_neighborhood(self):
        self.onto.add_node(OntologyNode(node_id="center", name="Center", node_type=NodeType.THEORY))
        self.onto.add_node(OntologyNode(node_id="neighbor", name="Neighbor", node_type=NodeType.THEORY))
        self.onto.add_relation(OntologyRelation(
            relation_id="r-cn", source_id="center", target_id="neighbor",
            relation_type=RelationType.RELATED_TO,
        ))
        hood = self.onto.get_neighborhood("center", depth=1)
        node_ids = {n["node_id"] for n in hood["nodes"]}
        assert "center" in node_ids
        assert "neighbor" in node_ids

    def test_stats(self):
        self.onto.add_node(OntologyNode(node_id="st-1", name="T", node_type=NodeType.THEORY))
        stats = self.onto.stats()
        assert "total_nodes" in stats
        assert stats["total_nodes"] >= 1

    def test_to_dict(self):
        d = self.onto.to_dict()
        assert "nodes" in d
        assert "relations" in d


# ──────────────────────────────────────────────
# Seeded ontology
# ──────────────────────────────────────────────

class TestSeededOntology:
    def setup_method(self):
        self.onto = PhysicsOntology()
        seed_ontology(self.onto)

    def test_seeded_node_count(self):
        stats = self.onto.stats()
        assert stats["total_nodes"] >= 50

    def test_seeded_relation_count(self):
        stats = self.onto.stats()
        assert stats["total_relations"] >= 30

    def test_quantum_mechanics_present(self):
        results = self.onto.search("quantum")
        assert len(results) > 0

    def test_has_theories(self):
        stats = self.onto.stats()
        by_type = stats.get("by_node_type", {})
        assert by_type.get(NodeType.THEORY.value, 0) > 0


# ──────────────────────────────────────────────
# Singleton
# ──────────────────────────────────────────────

class TestSingleton:
    def test_get_ontology_singleton(self):
        o1 = get_ontology()
        o2 = get_ontology()
        assert o1 is o2
