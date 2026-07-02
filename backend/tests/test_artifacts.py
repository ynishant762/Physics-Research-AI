"""Tests for Phase 20 — Artifact Repository."""

import pytest

from artifacts.types import ArtifactRecord, ArtifactType, ArtifactVersion
from artifacts.repository import ArtifactRepository, get_artifact_repo


# ──────────────────────────────────────────────
# ArtifactType
# ──────────────────────────────────────────────

class TestArtifactType:
    def test_all_types_present(self):
        expected = [
            "SUMMARY", "REFERENCE_LIST", "LITERATURE_REVIEW", "SYMBOLIC_EXPRESSION",
            "DERIVATION", "EQUATION", "SIMULATION_OUTPUT", "SIMULATION_GRAPH",
            "VERIFICATION_REPORT", "LESSON_PLAN", "EXERCISE", "LEARNING_PATH",
            "RAW_DATA", "ANNOTATION", "HYPOTHESIS",
        ]
        for name in expected:
            assert hasattr(ArtifactType, name)

    def test_string_enum(self):
        assert ArtifactType.SUMMARY == "summary"


# ──────────────────────────────────────────────
# ArtifactVersion
# ──────────────────────────────────────────────

class TestArtifactVersion:
    def test_to_dict(self):
        v = ArtifactVersion(version=1, content="hello", metadata={}, created_by="agent")
        d = v.to_dict()
        assert d["version"] == 1
        assert d["content"] == "hello"
        assert d["created_by"] == "agent"

    def test_defaults(self):
        v = ArtifactVersion(version=2, content="x")
        assert v.metadata == {}
        assert v.created_by == ""


# ──────────────────────────────────────────────
# ArtifactRecord
# ──────────────────────────────────────────────

class TestArtifactRecord:
    def test_auto_id(self):
        r = ArtifactRecord(name="X", artifact_type=ArtifactType.SUMMARY)
        assert len(r.artifact_id) == 36

    def test_current_version_empty(self):
        r = ArtifactRecord(name="X", artifact_type=ArtifactType.SUMMARY)
        assert r.current_version is None

    def test_current_version_with_versions(self):
        r = ArtifactRecord(name="X", artifact_type=ArtifactType.SUMMARY)
        v1 = ArtifactVersion(version=1, content="v1", created_by="a")
        v2 = ArtifactVersion(version=2, content="v2", created_by="b")
        r.versions.extend([v1, v2])
        assert r.current_version.version == 2
        assert r.current_version.content == "v2"

    def test_to_dict(self):
        r = ArtifactRecord(name="Test", artifact_type=ArtifactType.EQUATION)
        v = ArtifactVersion(version=1, content="E=mc^2", created_by="user")
        r.versions.append(v)
        d = r.to_dict()
        assert d["name"] == "Test"
        assert d["artifact_type"] == "equation"
        assert d["version_count"] == 1
        assert d["current_version"]["content"] == "E=mc^2"


# ──────────────────────────────────────────────
# ArtifactRepository (in-memory, no DB)
# ──────────────────────────────────────────────

class TestArtifactRepository:
    def setup_method(self):
        self.repo = ArtifactRepository()

    @pytest.mark.asyncio
    async def test_create_returns_record(self):
        record = await self.repo.create(
            artifact_type=ArtifactType.SUMMARY,
            name="My Summary",
            content="initial content",
        )
        assert isinstance(record, ArtifactRecord)
        assert len(record.artifact_id) == 36
        assert record.name == "My Summary"

    @pytest.mark.asyncio
    async def test_create_has_first_version(self):
        record = await self.repo.create(
            artifact_type=ArtifactType.EQUATION,
            name="Eq",
            content="E=mc^2",
            agent="user",
        )
        assert len(record.versions) == 1
        assert record.current_version.content == "E=mc^2"

    @pytest.mark.asyncio
    async def test_get_after_create(self):
        record = await self.repo.create(
            artifact_type=ArtifactType.SUMMARY,
            name="My Summary",
            content="content",
        )
        fetched = await self.repo.get(record.artifact_id)
        assert fetched is not None
        assert fetched.name == "My Summary"

    @pytest.mark.asyncio
    async def test_update_creates_new_version(self):
        record = await self.repo.create(
            artifact_type=ArtifactType.EQUATION,
            name="Eq",
            content="E=mc^2",
        )
        updated = await self.repo.update(record.artifact_id, content="E=mc^2 (updated)")
        assert len(updated.versions) == 2
        assert updated.current_version.version == 2
        assert updated.current_version.content == "E=mc^2 (updated)"

    @pytest.mark.asyncio
    async def test_update_preserves_old_version(self):
        record = await self.repo.create(
            artifact_type=ArtifactType.EQUATION,
            name="Eq",
            content="v1",
        )
        await self.repo.update(record.artifact_id, content="v2")
        fetched = await self.repo.get(record.artifact_id)
        assert fetched.versions[0].content == "v1"
        assert fetched.versions[1].content == "v2"

    @pytest.mark.asyncio
    async def test_update_unknown_raises(self):
        with pytest.raises(KeyError):
            await self.repo.update("nonexistent-id", content="x")

    @pytest.mark.asyncio
    async def test_get_version(self):
        record = await self.repo.create(
            artifact_type=ArtifactType.EQUATION, name="Eq", content="v1"
        )
        await self.repo.update(record.artifact_id, content="v2")
        v1 = await self.repo.get_version(record.artifact_id, 1)
        assert v1 is not None
        assert v1.content == "v1"

    @pytest.mark.asyncio
    async def test_get_version_not_found(self):
        record = await self.repo.create(
            artifact_type=ArtifactType.EQUATION, name="Eq", content="v1"
        )
        v = await self.repo.get_version(record.artifact_id, 99)
        assert v is None

    @pytest.mark.asyncio
    async def test_list_all(self):
        await self.repo.create(artifact_type=ArtifactType.SUMMARY, name="A", content="x")
        await self.repo.create(artifact_type=ArtifactType.EQUATION, name="B", content="y")
        result = await self.repo.list()
        assert len(result) >= 2

    @pytest.mark.asyncio
    async def test_list_filter_by_type(self):
        await self.repo.create(artifact_type=ArtifactType.SUMMARY, name="S", content="x")
        await self.repo.create(artifact_type=ArtifactType.EQUATION, name="E", content="y")
        summaries = await self.repo.list(artifact_type=ArtifactType.SUMMARY)
        assert all(r.artifact_type == ArtifactType.SUMMARY for r in summaries)

    @pytest.mark.asyncio
    async def test_list_filter_by_project(self):
        await self.repo.create(artifact_type=ArtifactType.SUMMARY, name="A", content="x", project_id="p1")
        await self.repo.create(artifact_type=ArtifactType.SUMMARY, name="B", content="y", project_id="p2")
        result = await self.repo.list(project_id="p1")
        assert all(r.project_id == "p1" for r in result)

    @pytest.mark.asyncio
    async def test_list_filter_by_tags(self):
        await self.repo.create(artifact_type=ArtifactType.SUMMARY, name="T", content="x", tags=["physics"])
        await self.repo.create(artifact_type=ArtifactType.SUMMARY, name="U", content="y", tags=["math"])
        result = await self.repo.list(tags=["physics"])
        assert all("physics" in r.tags for r in result)

    @pytest.mark.asyncio
    async def test_delete_returns_true(self):
        record = await self.repo.create(artifact_type=ArtifactType.SUMMARY, name="D", content="x")
        result = await self.repo.delete(record.artifact_id)
        assert result is True
        assert await self.repo.get(record.artifact_id) is None

    @pytest.mark.asyncio
    async def test_delete_nonexistent_returns_false(self):
        result = await self.repo.delete("does-not-exist")
        assert result is False

    @pytest.mark.asyncio
    async def test_get_nonexistent(self):
        assert await self.repo.get("does-not-exist") is None

    @pytest.mark.asyncio
    async def test_stats(self):
        await self.repo.create(artifact_type=ArtifactType.SUMMARY, name="S", content="x")
        stats = self.repo.stats()
        assert stats["total_artifacts"] >= 1
        assert "by_type" in stats
        assert "total_versions" in stats

    def test_singleton(self):
        r1 = get_artifact_repo()
        r2 = get_artifact_repo()
        assert r1 is r2
