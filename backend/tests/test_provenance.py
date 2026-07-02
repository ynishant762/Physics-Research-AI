"""Tests for Phase 18 — Provenance System (mocked DB)."""

import pytest
from unittest.mock import patch

from tests.mock_db import InMemorySessionFactory
from provenance.tracker import (
    ProvenanceTracker, ProvenanceStore, StatementProvenance,
    _statement_id, get_provenance_tracker,
)


# ──────────────────────────────────────────────
# _statement_id (MD5 hash — pure logic)
# ──────────────────────────────────────────────

class TestStatementId:
    def test_deterministic(self):
        s1 = _statement_id("hello world")
        s2 = _statement_id("hello world")
        assert s1 == s2

    def test_different_texts(self):
        s1 = _statement_id("text A")
        s2 = _statement_id("text B")
        assert s1 != s2

    def test_is_string(self):
        assert isinstance(_statement_id("test"), str)

    def test_md5_length(self):
        sid = _statement_id("test")
        assert len(sid) == 32  # MD5 hex digest


# ──────────────────────────────────────────────
# StatementProvenance (dataclass — pure logic)
# ──────────────────────────────────────────────

class TestStatementProvenance:
    def _make(self, text="The speed of light is 3e8 m/s"):
        return StatementProvenance(
            statement_id=_statement_id(text),
            statement_text=text,
            source_paper_id="paper-001",
            source_paper_title="Optics Review",
            source_paragraph="Section 2.1",
            source_page=12,
            source_equation="c = 3e8",
            reasoning_chain=["step1", "step2"],
            agent_name="ResearchDirector",
            request_id="req-001",
            confidence=0.97,
            retrieval_score=0.88,
            verification_score=0.99,
        )

    def test_to_dict(self):
        sp = self._make()
        d = sp.to_dict()
        assert d["source_paper_id"] == "paper-001"
        assert d["confidence"] == 0.97
        assert isinstance(d["reasoning_chain"], list)

    def test_from_dict_roundtrip(self):
        sp = self._make()
        d = sp.to_dict()
        sp2 = StatementProvenance.from_dict(d)
        assert sp2.statement_id == sp.statement_id
        assert sp2.confidence == sp.confidence

    def test_reasoning_chain_preserved(self):
        sp = self._make()
        d = sp.to_dict()
        sp2 = StatementProvenance.from_dict(d)
        assert sp2.reasoning_chain == ["step1", "step2"]

    def test_default_scores(self):
        sp = StatementProvenance(
            statement_id="abc", statement_text="test",
        )
        assert sp.confidence == 1.0
        assert sp.retrieval_score == 0.0


# ──────────────────────────────────────────────
# ProvenanceStore (mocked DB)
# ──────────────────────────────────────────────

@pytest.fixture
def store_with_db():
    db = InMemorySessionFactory()
    with patch("provenance.tracker.AsyncSessionLocal", db):
        store = ProvenanceStore()
        yield store, db


class TestProvenanceStore:
    @pytest.mark.asyncio
    async def test_save_and_get(self, store_with_db):
        store, _ = store_with_db
        text = "E=mc^2 is the mass-energy relation"
        sp = StatementProvenance(
            statement_id=_statement_id(text),
            statement_text=text,
            source_paper_id="p-1",
            source_paper_title="Relativity",
            source_paragraph="Sec 1",
            source_page=1,
            reasoning_chain=[],
            agent_name="AgentA",
            request_id="req-1",
            confidence=0.9,
        )
        await store.save(sp)
        result = await store.get(sp.statement_id)
        assert result is not None
        assert result.statement_id == sp.statement_id

    @pytest.mark.asyncio
    async def test_get_nonexistent(self, store_with_db):
        store, _ = store_with_db
        result = await store.get("nonexistent-id")
        assert result is None

    @pytest.mark.asyncio
    async def test_get_by_request(self, store_with_db):
        store, _ = store_with_db
        sp = StatementProvenance(
            statement_id=_statement_id("Photons are massless"),
            statement_text="Photons are massless",
            source_paper_id="p-1",
            source_paper_title="QM",
            source_paragraph="intro",
            source_page=1,
            reasoning_chain=[],
            agent_name="A",
            request_id="req-unique-x",
            confidence=0.9,
        )
        await store.save(sp)
        results = await store.get_by_request("req-unique-x")
        assert len(results) >= 1

    @pytest.mark.asyncio
    async def test_search_by_text(self, store_with_db):
        store, _ = store_with_db
        text = "Neutron stars are incredibly dense"
        sp = StatementProvenance(
            statement_id=_statement_id(text),
            statement_text=text,
            source_paper_id="p-1",
            source_paper_title="Astrophysics",
            source_paragraph="intro",
            source_page=1,
            reasoning_chain=[],
            agent_name="A",
            request_id="r",
            confidence=0.9,
        )
        await store.save(sp)
        results = await store.search(text="dense")
        assert any("dense" in r.statement_text for r in results)

    @pytest.mark.asyncio
    async def test_search_by_agent(self, store_with_db):
        store, _ = store_with_db
        sp = StatementProvenance(
            statement_id=_statement_id("test search agent"),
            statement_text="test search agent",
            source_paper_id="p-1",
            source_paper_title="T",
            source_paragraph="p",
            source_page=1,
            reasoning_chain=[],
            agent_name="SpecialAgent",
            request_id="r",
            confidence=0.9,
        )
        await store.save(sp)
        results = await store.search(agent="SpecialAgent")
        assert all(r.agent_name == "SpecialAgent" for r in results)

    @pytest.mark.asyncio
    async def test_search_min_confidence(self, store_with_db):
        store, _ = store_with_db
        sp = StatementProvenance(
            statement_id=_statement_id("low confidence statement"),
            statement_text="low confidence statement",
            source_paper_id="p-1",
            source_paper_title="T",
            source_paragraph="p",
            source_page=1,
            reasoning_chain=[],
            agent_name="A",
            request_id="r",
            confidence=0.3,
        )
        await store.save(sp)
        results = await store.search(min_confidence=0.95)
        assert all(r.confidence >= 0.95 for r in results)


# ──────────────────────────────────────────────
# ProvenanceTracker (mocked DB)
# ──────────────────────────────────────────────

@pytest.fixture
def tracker_with_db():
    db = InMemorySessionFactory()
    with patch("provenance.tracker.AsyncSessionLocal", db):
        tracker = ProvenanceTracker()
        yield tracker, db


class TestProvenanceTracker:
    @pytest.mark.asyncio
    async def test_track_returns_statement_id(self, tracker_with_db):
        tracker, _ = tracker_with_db
        sid = await tracker.track(
            statement="Quantum mechanics describes the subatomic world",
            source_paper_id="p-1",
            source_paper_title="QM Introduction",
            source_paragraph="Abstract",
            source_page=1,
            agent_name="SearchAgent",
            request_id="req-2",
            confidence=0.88,
        )
        assert isinstance(sid, str)
        assert len(sid) == 32

    @pytest.mark.asyncio
    async def test_track_deterministic(self, tracker_with_db):
        tracker, _ = tracker_with_db
        text = "Entropy increases in isolated systems"
        sid1 = await tracker.track(
            statement=text, source_paper_id="p-1",
            source_paper_title="Thermodynamics", source_paragraph="p1",
            source_page=1, agent_name="A", request_id="r1",
        )
        sid2 = await tracker.track(
            statement=text, source_paper_id="p-2",
            source_paper_title="Different Paper", source_paragraph="p2",
            source_page=2, agent_name="B", request_id="r2",
        )
        assert sid1 == sid2

    @pytest.mark.asyncio
    async def test_inspect(self, tracker_with_db):
        tracker, _ = tracker_with_db
        text = "The Higgs boson was discovered in 2012"
        sid = await tracker.track(
            statement=text, source_paper_id="p-1",
            source_paper_title="Particle Physics", source_paragraph="intro",
            source_page=1, agent_name="KnowledgeExtractor", request_id="r-3",
        )
        result = await tracker.inspect(sid)
        assert result is not None
        assert result.statement_text == text

    @pytest.mark.asyncio
    async def test_get_request_provenance(self, tracker_with_db):
        tracker, _ = tracker_with_db
        await tracker.track(
            statement="Black holes have event horizons",
            source_paper_id="p-1",
            source_paper_title="GR", source_paragraph="ch1",
            source_page=1, agent_name="A", request_id="req-uniq-99",
        )
        results = await tracker.get_request_provenance("req-uniq-99")
        assert len(results) >= 1

    @pytest.mark.asyncio
    async def test_annotate_text(self, tracker_with_db):
        tracker, _ = tracker_with_db
        text = "Newton's second law states F=ma"
        sid = await tracker.track(
            statement=text, source_paper_id="p-1",
            source_paper_title="Mechanics", source_paragraph="ch2",
            source_page=5, agent_name="A", request_id="r-4",
        )
        annotated = await tracker.annotate_text(
            "Newton's second law states F=ma in classical mechanics",
            {text: sid},
        )
        assert "[prov:" in annotated

    def test_singleton(self):
        t1 = get_provenance_tracker()
        t2 = get_provenance_tracker()
        assert t1 is t2
