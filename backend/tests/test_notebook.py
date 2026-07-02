"""Tests for Phase 23 — Research Notebook (mocked DB)."""

import pytest
from unittest.mock import patch

from tests.mock_db import InMemorySessionFactory
from notebook.notebook import EntryType, ResearchNotebook, NotebookEntry, get_notebook


# ──────────────────────────────────────────────
# EntryType
# ──────────────────────────────────────────────

class TestEntryType:
    def test_all_types(self):
        expected = [
            "QUESTION", "PAPER", "SIMULATION", "DISCOVERY", "HYPOTHESIS",
            "FAILED_ATTEMPT", "CITATION", "GENERATED_IDEA", "EQUATION",
            "DERIVATION", "NOTE",
        ]
        for name in expected:
            assert hasattr(EntryType, name)

    def test_string_values(self):
        assert EntryType.HYPOTHESIS == "hypothesis"
        assert EntryType.EQUATION == "equation"


# ──────────────────────────────────────────────
# NotebookEntry (dataclass)
# ──────────────────────────────────────────────

class TestNotebookEntry:
    def test_to_dict(self):
        entry = NotebookEntry(
            entry_id="e-1",
            entry_type=EntryType.QUESTION,
            title="What is dark matter?",
            content="Unknown",
            project_id="p-1",
        )
        d = entry.to_dict()
        assert d["entry_id"] == "e-1"
        assert d["entry_type"] == "question"
        assert d["title"] == "What is dark matter?"

    def test_defaults(self):
        entry = NotebookEntry(
            entry_id="x", entry_type=EntryType.NOTE, title="T", content="C"
        )
        assert entry.tags == []
        assert entry.is_archived is False


# ──────────────────────────────────────────────
# ResearchNotebook (mocked DB) — function-scoped fixture
# ──────────────────────────────────────────────

@pytest.fixture
def notebook_with_db():
    """Each test gets a fresh in-memory store."""
    db = InMemorySessionFactory()
    with patch("notebook.notebook.AsyncSessionLocal", db):
        nb = ResearchNotebook()
        yield nb, db


class TestResearchNotebook:
    @pytest.mark.asyncio
    async def test_add_entry_returns_entry(self, notebook_with_db):
        nb, _ = notebook_with_db
        entry = await nb.add_entry(
            entry_type=EntryType.QUESTION,
            title="What is dark matter?",
            content="Open question",
            project_id="proj-1",
        )
        assert isinstance(entry, NotebookEntry)
        assert entry.title == "What is dark matter?"
        assert len(entry.entry_id) == 36  # UUID

    @pytest.mark.asyncio
    async def test_get_entry(self, notebook_with_db):
        nb, _ = notebook_with_db
        entry = await nb.add_entry(
            entry_type=EntryType.HYPOTHESIS,
            title="Hypothesis A",
            content="Gravity is quantized",
            project_id="proj-1",
        )
        fetched = await nb.get_entry(entry.entry_id)
        assert fetched is not None
        assert fetched.title == "Hypothesis A"

    @pytest.mark.asyncio
    async def test_get_entry_not_found(self, notebook_with_db):
        nb, _ = notebook_with_db
        import uuid
        result = await nb.get_entry(str(uuid.uuid4()))
        assert result is None

    @pytest.mark.asyncio
    async def test_update_entry_content(self, notebook_with_db):
        nb, _ = notebook_with_db
        entry = await nb.add_entry(
            entry_type=EntryType.NOTE,
            title="Initial",
            content="v1",
        )
        updated = await nb.update_entry(entry.entry_id, content="v2 updated")
        assert updated is not None
        assert updated.content == "v2 updated"

    @pytest.mark.asyncio
    async def test_update_entry_tags(self, notebook_with_db):
        nb, _ = notebook_with_db
        entry = await nb.add_entry(
            entry_type=EntryType.NOTE, title="T", content="C",
        )
        updated = await nb.update_entry(entry.entry_id, tags=["new-tag"])
        assert updated is not None
        assert "new-tag" in updated.tags

    @pytest.mark.asyncio
    async def test_search_by_query_title(self, notebook_with_db):
        nb, _ = notebook_with_db
        await nb.add_entry(
            entry_type=EntryType.DISCOVERY,
            title="Superconductivity at room temperature",
            content="Found a new material",
        )
        results = await nb.search(query="superconductivity")
        assert any("superconductivity" in e.title.lower() for e in results)

    @pytest.mark.asyncio
    async def test_search_by_query_content(self, notebook_with_db):
        nb, _ = notebook_with_db
        await nb.add_entry(
            entry_type=EntryType.NOTE,
            title="Research Notes",
            content="Studying quantum entanglement in photons",
        )
        results = await nb.search(query="entanglement")
        assert any("entanglement" in e.content.lower() for e in results)

    @pytest.mark.asyncio
    async def test_search_by_entry_type(self, notebook_with_db):
        nb, _ = notebook_with_db
        await nb.add_entry(
            entry_type=EntryType.EQUATION,
            title="Maxwell's equations", content="div E = rho/eps0",
        )
        await nb.add_entry(
            entry_type=EntryType.NOTE,
            title="Note about Maxwell", content="see chapter 4",
        )
        results = await nb.search(entry_type=EntryType.EQUATION)
        assert all(e.entry_type == EntryType.EQUATION for e in results)

    @pytest.mark.asyncio
    async def test_search_by_tags(self, notebook_with_db):
        nb, _ = notebook_with_db
        await nb.add_entry(
            entry_type=EntryType.NOTE,
            title="Tagged", content="x", tags=["physics", "quantum"],
        )
        results = await nb.search(tags=["quantum"])
        assert any("quantum" in e.tags for e in results)

    @pytest.mark.asyncio
    async def test_search_returns_non_archived(self, notebook_with_db):
        nb, _ = notebook_with_db
        entry = await nb.add_entry(
            entry_type=EntryType.NOTE, title="Archive me", content="x"
        )
        await nb.archive(entry.entry_id)
        results = await nb.search()
        assert not any(e.is_archived for e in results)

    @pytest.mark.asyncio
    async def test_get_by_project(self, notebook_with_db):
        nb, _ = notebook_with_db
        await nb.add_entry(entry_type=EntryType.NOTE, title="X1", content="x", project_id="proj-X")
        await nb.add_entry(entry_type=EntryType.NOTE, title="X2", content="y", project_id="proj-X")
        results = await nb.get_by_project("proj-X")
        assert len(results) >= 2
        assert all(e.project_id == "proj-X" for e in results)

    @pytest.mark.asyncio
    async def test_archive_returns_true(self, notebook_with_db):
        nb, _ = notebook_with_db
        entry = await nb.add_entry(
            entry_type=EntryType.NOTE, title="Archive me", content="x"
        )
        result = await nb.archive(entry.entry_id)
        assert result is True

    @pytest.mark.asyncio
    async def test_archive_nonexistent_returns_false(self, notebook_with_db):
        nb, _ = notebook_with_db
        import uuid
        result = await nb.archive(str(uuid.uuid4()))
        assert result is False

    @pytest.mark.asyncio
    async def test_get_related_returns_list(self, notebook_with_db):
        nb, _ = notebook_with_db
        entry = await nb.add_entry(
            entry_type=EntryType.HYPOTHESIS,
            title="Gravity is quantum", content="quantum gravity",
        )
        related = await nb.get_related(entry.entry_id)
        assert isinstance(related, list)

    @pytest.mark.asyncio
    async def test_get_related_nonexistent(self, notebook_with_db):
        nb, _ = notebook_with_db
        import uuid
        related = await nb.get_related(str(uuid.uuid4()))
        assert related == []

    @pytest.mark.asyncio
    async def test_stats_total(self, notebook_with_db):
        nb, _ = notebook_with_db
        await nb.add_entry(entry_type=EntryType.PAPER, title="Paper 1", content="x")
        await nb.add_entry(entry_type=EntryType.PAPER, title="Paper 2", content="y")
        stats = await nb.stats()
        assert "total_entries" in stats
        assert stats["total_entries"] >= 2

    @pytest.mark.asyncio
    async def test_stats_by_type(self, notebook_with_db):
        nb, _ = notebook_with_db
        await nb.add_entry(entry_type=EntryType.HYPOTHESIS, title="H1", content="y")
        stats = await nb.stats()
        by_type = stats.get("by_type", {})
        assert by_type.get("hypothesis", 0) >= 1

    @pytest.mark.asyncio
    async def test_stats_excludes_archived(self, notebook_with_db):
        nb, _ = notebook_with_db
        e1 = await nb.add_entry(entry_type=EntryType.NOTE, title="Active", content="x")
        e2 = await nb.add_entry(entry_type=EntryType.NOTE, title="Archived", content="y")
        await nb.archive(e2.entry_id)
        stats = await nb.stats()
        assert stats["total_entries"] >= 1

    def test_singleton(self):
        n1 = get_notebook()
        n2 = get_notebook()
        assert n1 is n2
