"""Tests for Phase 17 — Experiment Tracking (mocked DB)."""

import pytest
from unittest.mock import patch

from tests.mock_db import InMemorySessionFactory
from experiment.tracker import ExperimentConfig, ExperimentTracker, get_tracker


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _config(**kwargs) -> ExperimentConfig:
    defaults = dict(
        name="test-run",
        description="unit test",
        prompt_version="v1",
        retrieval_strategy="hybrid",
        embedding_model="all-minilm",
        reranker="cross-encoder",
        selected_model="llama3",
        chunk_size=512,
        graph_weighting=0.5,
    )
    defaults.update(kwargs)
    return ExperimentConfig(**defaults)


# ──────────────────────────────────────────────
# ExperimentConfig
# ──────────────────────────────────────────────

class TestExperimentConfig:
    def test_creation(self):
        cfg = _config()
        assert cfg.name == "test-run"
        assert cfg.chunk_size == 512

    def test_tags_default_empty(self):
        cfg = _config()
        assert cfg.tags == []

    def test_custom_tags(self):
        cfg = _config(tags=["v2", "test"])
        assert "v2" in cfg.tags

    def test_graph_weighting(self):
        cfg = _config(graph_weighting=0.7)
        assert cfg.graph_weighting == 0.7


# ──────────────────────────────────────────────
# ExperimentTracker (mocked DB)
# ──────────────────────────────────────────────

@pytest.fixture
def tracker_with_db():
    db = InMemorySessionFactory()
    with patch("experiment.tracker.AsyncSessionLocal", db):
        tracker = ExperimentTracker()
        yield tracker, db


class TestExperimentTracker:
    @pytest.mark.asyncio
    async def test_start_run_returns_id(self, tracker_with_db):
        tracker, _ = tracker_with_db
        run_id = await tracker.start_run(_config())
        assert isinstance(run_id, str)
        assert len(run_id) == 36  # UUID format

    @pytest.mark.asyncio
    async def test_get_run(self, tracker_with_db):
        tracker, _ = tracker_with_db
        run_id = await tracker.start_run(_config(name="my-exp"))
        run = await tracker.get_run(run_id)
        assert run is not None
        assert run["name"] == "my-exp"

    @pytest.mark.asyncio
    async def test_get_run_not_found(self, tracker_with_db):
        tracker, _ = tracker_with_db
        import uuid
        result = await tracker.get_run(str(uuid.uuid4()))
        assert result is None

    @pytest.mark.asyncio
    async def test_log_score(self, tracker_with_db):
        tracker, _ = tracker_with_db
        run_id = await tracker.start_run(_config())
        await tracker.log_score(run_id, "physics_qa", 0.85)
        run = await tracker.get_run(run_id)
        scores = run.get("benchmark_scores", {})
        assert scores.get("physics_qa") == 0.85

    @pytest.mark.asyncio
    async def test_log_multiple_scores_no_overwrite(self, tracker_with_db):
        tracker, _ = tracker_with_db
        run_id = await tracker.start_run(_config())
        await tracker.log_score(run_id, "physics_qa", 0.85)
        await tracker.log_score(run_id, "retrieval", 0.90)
        run = await tracker.get_run(run_id)
        scores = run["benchmark_scores"]
        assert scores["physics_qa"] == 0.85
        assert scores["retrieval"] == 0.90

    @pytest.mark.asyncio
    async def test_log_latency(self, tracker_with_db):
        tracker, _ = tracker_with_db
        run_id = await tracker.start_run(_config())
        await tracker.log_latency(run_id, 123.4)
        run = await tracker.get_run(run_id)
        assert run["latency_ms"] == 123.4

    @pytest.mark.asyncio
    async def test_log_memory(self, tracker_with_db):
        tracker, _ = tracker_with_db
        run_id = await tracker.start_run(_config())
        await tracker.log_memory(run_id, 512.0)
        run = await tracker.get_run(run_id)
        assert run["memory_usage_mb"] == 512.0

    @pytest.mark.asyncio
    async def test_complete_run(self, tracker_with_db):
        tracker, _ = tracker_with_db
        run_id = await tracker.start_run(_config())
        await tracker.complete_run(run_id)
        run = await tracker.get_run(run_id)
        assert run["status"] == "completed"

    @pytest.mark.asyncio
    async def test_list_runs(self, tracker_with_db):
        tracker, _ = tracker_with_db
        await tracker.start_run(_config(name="run-1"))
        await tracker.start_run(_config(name="run-2"))
        runs = await tracker.list_runs()
        names = [r["name"] for r in runs]
        assert "run-1" in names
        assert "run-2" in names

    @pytest.mark.asyncio
    async def test_list_runs_filter_model(self, tracker_with_db):
        tracker, _ = tracker_with_db
        await tracker.start_run(_config(name="llama-run", selected_model="llama3"))
        await tracker.start_run(_config(name="mistral-run", selected_model="mistral"))
        runs = await tracker.list_runs(model="llama3")
        assert all(r["selected_model"] == "llama3" for r in runs)

    @pytest.mark.asyncio
    async def test_list_runs_filter_tags(self, tracker_with_db):
        tracker, _ = tracker_with_db
        await tracker.start_run(_config(name="tagged", tags=["special"]))
        await tracker.start_run(_config(name="plain"))
        runs = await tracker.list_runs(tags=["special"])
        assert all("special" in r.get("tags", []) for r in runs)

    @pytest.mark.asyncio
    async def test_compare_runs(self, tracker_with_db):
        tracker, _ = tracker_with_db
        id1 = await tracker.start_run(_config(name="r1"))
        id2 = await tracker.start_run(_config(name="r2"))
        await tracker.log_score(id1, "physics_qa", 0.8)
        await tracker.log_score(id2, "physics_qa", 0.9)
        result = await tracker.compare_runs([id1, id2])
        assert "benchmark_comparison" in result
        assert "best_per_benchmark" in result
        assert "overall_ranking" in result

    @pytest.mark.asyncio
    async def test_compare_best_per_benchmark(self, tracker_with_db):
        tracker, _ = tracker_with_db
        id1 = await tracker.start_run(_config(name="r1"))
        id2 = await tracker.start_run(_config(name="r2"))
        await tracker.log_score(id1, "physics_qa", 0.7)
        await tracker.log_score(id2, "physics_qa", 0.95)
        result = await tracker.compare_runs([id1, id2])
        best = result["best_per_benchmark"]
        assert best.get("physics_qa") == id2

    @pytest.mark.asyncio
    async def test_compare_empty_list(self, tracker_with_db):
        tracker, _ = tracker_with_db
        result = await tracker.compare_runs([])
        assert result["runs"] == []
        assert result["overall_ranking"] == []

    def test_singleton(self):
        t1 = get_tracker()
        t2 = get_tracker()
        assert t1 is t2
