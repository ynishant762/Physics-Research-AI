"""Unit tests for the Physics World Model seed data and schema (no DB required)."""

import pytest
from world_model.schema import PhysicsConcept, PhysicsLaw, PhysicsRelation, PhysicsHypothesis
from world_model.seed_data import SEED_CONCEPTS, SEED_LAWS, SEED_RELATIONS, SEED_FRONTIERS


# ── Schema dataclasses ─────────────────────────────────────────────────────────

class TestSchemaDataclasses:

    def test_concept_defaults(self):
        c = PhysicsConcept(name="test", domain="quantum", description="test concept")
        assert c.aliases == []
        assert c.properties == {}
        assert 0.0 <= c.importance <= 1.0

    def test_law_defaults(self):
        l = PhysicsLaw(name="Test Law", domain="classical", description="desc")
        assert l.equation == ""
        assert l.conditions == []
        assert l.year is None
        assert l.authors == []

    def test_relation_defaults(self):
        r = PhysicsRelation("a", "b", "analogy", "test")
        assert r.strength == 0.5
        assert r.source == "seed"

    def test_hypothesis_defaults(self):
        h = PhysicsHypothesis(title="Test", hypothesis="A hypothesis")
        assert h.status == "generated"
        assert h.concepts == []
        assert h.evidence == []


# ── Seed data integrity ────────────────────────────────────────────────────────

class TestSeedDataIntegrity:

    def test_concept_count(self):
        assert len(SEED_CONCEPTS) >= 30

    def test_law_count(self):
        assert len(SEED_LAWS) >= 10

    def test_relation_count(self):
        assert len(SEED_RELATIONS) >= 20

    def test_frontier_count(self):
        assert len(SEED_FRONTIERS) >= 5

    def test_all_concepts_have_name_and_domain(self):
        for c in SEED_CONCEPTS:
            assert c.name, f"Concept missing name: {c}"
            assert c.domain, f"Concept '{c.name}' missing domain"
            assert c.description, f"Concept '{c.name}' missing description"

    def test_all_laws_have_name_and_domain(self):
        for l in SEED_LAWS:
            assert l.name
            assert l.domain

    def test_all_relations_have_from_to_type(self):
        valid_types = {"derivation", "application", "contradiction",
                       "generalization", "specialization", "analogy"}
        for r in SEED_RELATIONS:
            assert r.from_concept
            assert r.to_concept
            assert r.relation_type in valid_types, \
                f"Invalid type '{r.relation_type}' in relation {r.from_concept}→{r.to_concept}"

    def test_concept_names_unique(self):
        names = [c.name for c in SEED_CONCEPTS]
        assert len(names) == len(set(names)), "Duplicate concept names in seed data"

    def test_law_names_unique(self):
        names = [l.name for l in SEED_LAWS]
        assert len(names) == len(set(names))

    def test_importance_in_range(self):
        for c in SEED_CONCEPTS:
            assert 0.0 <= c.importance <= 1.0, \
                f"Importance out of range for '{c.name}': {c.importance}"

    def test_frontiers_have_required_fields(self):
        for f in SEED_FRONTIERS:
            assert "area" in f
            assert "description" in f
            assert "domains" in f
            assert isinstance(f["domains"], list)
            assert len(f["domains"]) >= 1

    def test_domains_are_known(self):
        known = {"classical", "quantum", "thermodynamics", "electromagnetic",
                 "statistical", "relativity", "condensed_matter", "particle",
                 "cosmology", "gravitational_wave", "other"}
        for c in SEED_CONCEPTS:
            assert c.domain in known, f"Unknown domain '{c.domain}' for concept '{c.name}'"

    def test_contradictions_exist(self):
        contradictions = [r for r in SEED_RELATIONS if r.relation_type == "contradiction"]
        assert len(contradictions) >= 2, "Seed data should have known contradictions (tensions in physics)"

    def test_cross_domain_relations_exist(self):
        # Check at least some relations connect different domains
        concept_domains = {c.name: c.domain for c in SEED_CONCEPTS}
        cross = [
            r for r in SEED_RELATIONS
            if concept_domains.get(r.from_concept) != concept_domains.get(r.to_concept)
            and concept_domains.get(r.from_concept) is not None
            and concept_domains.get(r.to_concept) is not None
        ]
        assert len(cross) >= 5, "Should have cross-domain relations for bridges"
