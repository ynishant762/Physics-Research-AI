"""Experiment tracker — records runs to PostgreSQL (Phase 17).

Historical results are NEVER overwritten — each run is immutable once completed.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from loguru import logger
from sqlalchemy import select, text

from db.database import AsyncSessionLocal
from experiment.models import ExperimentRun as ExperimentRunModel


@dataclass
class ExperimentConfig:
    name: str
    description: str = ""
    prompt_version: str = "v1.0"
    retrieval_strategy: str = "hybrid"
    embedding_model: str = ""
    reranker: str = ""
    selected_model: str = ""
    chunk_size: int = 512
    graph_weighting: float = 0.5
    tags: List[str] = field(default_factory=list)
    notes: str = ""


def _row_to_dict(row: ExperimentRunModel) -> Dict[str, Any]:
    return {
        "run_id": str(row.id),
        "name": row.name,
        "description": row.description,
        "prompt_version": row.prompt_version,
        "retrieval_strategy": row.retrieval_strategy,
        "embedding_model": row.embedding_model,
        "reranker": row.reranker,
        "selected_model": row.selected_model,
        "chunk_size": row.chunk_size,
        "graph_weighting": row.graph_weighting,
        "benchmark_scores": json.loads(row.benchmark_scores_json or "{}"),
        "latency_ms": row.latency_ms,
        "memory_usage_mb": row.memory_usage_mb,
        "tags": json.loads(row.tags_json or "[]"),
        "notes": row.notes,
        "status": row.status,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "completed_at": row.completed_at.isoformat() if row.completed_at else None,
    }


class ExperimentTracker:
    """Creates and tracks experiment runs in PostgreSQL."""

    async def _ensure_table(self) -> None:
        from db.database import engine, Base
        from experiment.models import ExperimentRun  # noqa — trigger registration
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
        except Exception as exc:
            logger.warning(f"[experiment] Table ensure failed: {exc}")

    async def start_run(self, config: ExperimentConfig) -> str:
        await self._ensure_table()
        run_id = uuid.uuid4()
        row = ExperimentRunModel(
            id=run_id,
            name=config.name,
            description=config.description,
            prompt_version=config.prompt_version,
            retrieval_strategy=config.retrieval_strategy,
            embedding_model=config.embedding_model,
            reranker=config.reranker,
            selected_model=config.selected_model,
            chunk_size=config.chunk_size,
            graph_weighting=config.graph_weighting,
            benchmark_scores_json="{}",
            tags_json=json.dumps(config.tags),
            notes=config.notes,
            status="running",
        )
        async with AsyncSessionLocal() as session:
            session.add(row)
            await session.commit()
        logger.info(f"[experiment] Started run {run_id} ({config.name!r})")
        return str(run_id)

    async def log_score(self, run_id: str, benchmark: str, score: float) -> None:
        async with AsyncSessionLocal() as session:
            stmt = select(ExperimentRunModel).where(
                ExperimentRunModel.id == uuid.UUID(run_id)
            )
            result = await session.execute(stmt)
            row = result.scalar_one_or_none()
            if row is None:
                logger.warning(f"[experiment] log_score: run {run_id} not found")
                return
            scores = json.loads(row.benchmark_scores_json or "{}")
            scores[benchmark] = score
            row.benchmark_scores_json = json.dumps(scores)
            await session.commit()

    async def log_latency(self, run_id: str, latency_ms: float) -> None:
        async with AsyncSessionLocal() as session:
            stmt = select(ExperimentRunModel).where(
                ExperimentRunModel.id == uuid.UUID(run_id)
            )
            result = await session.execute(stmt)
            row = result.scalar_one_or_none()
            if row:
                row.latency_ms = latency_ms
                await session.commit()

    async def log_memory(self, run_id: str, memory_mb: float) -> None:
        async with AsyncSessionLocal() as session:
            stmt = select(ExperimentRunModel).where(
                ExperimentRunModel.id == uuid.UUID(run_id)
            )
            result = await session.execute(stmt)
            row = result.scalar_one_or_none()
            if row:
                row.memory_usage_mb = memory_mb
                await session.commit()

    async def complete_run(self, run_id: str, status: str = "completed") -> None:
        async with AsyncSessionLocal() as session:
            stmt = select(ExperimentRunModel).where(
                ExperimentRunModel.id == uuid.UUID(run_id)
            )
            result = await session.execute(stmt)
            row = result.scalar_one_or_none()
            if row:
                row.status = status
                row.completed_at = datetime.utcnow()
                await session.commit()

    async def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        async with AsyncSessionLocal() as session:
            stmt = select(ExperimentRunModel).where(
                ExperimentRunModel.id == uuid.UUID(run_id)
            )
            result = await session.execute(stmt)
            row = result.scalar_one_or_none()
            return _row_to_dict(row) if row else None

    async def list_runs(
        self,
        limit: int = 50,
        offset: int = 0,
        tags: Optional[List[str]] = None,
        model: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        async with AsyncSessionLocal() as session:
            stmt = select(ExperimentRunModel).order_by(
                ExperimentRunModel.created_at.desc()
            ).limit(limit).offset(offset)
            if model:
                stmt = stmt.where(ExperimentRunModel.selected_model == model)
            result = await session.execute(stmt)
            rows = result.scalars().all()
            data = [_row_to_dict(r) for r in rows]
            if tags:
                tag_set = set(tags)
                data = [
                    d for d in data
                    if tag_set.intersection(d.get("tags", []))
                ]
            return data

    async def compare_runs(self, run_ids: List[str]) -> Dict[str, Any]:
        runs = []
        for rid in run_ids:
            r = await self.get_run(rid)
            if r:
                runs.append(r)

        if not runs:
            return {"runs": [], "benchmark_comparison": {}, "best_per_benchmark": {}, "overall_ranking": []}

        # Collect all benchmark names
        all_benchmarks: set = set()
        for r in runs:
            all_benchmarks.update(r["benchmark_scores"].keys())

        benchmark_comparison: Dict[str, Dict] = {}
        for bm in all_benchmarks:
            benchmark_comparison[bm] = {
                r["run_id"]: r["benchmark_scores"].get(bm) for r in runs
            }

        best_per_benchmark: Dict[str, str] = {}
        for bm, scores in benchmark_comparison.items():
            valid = {k: v for k, v in scores.items() if v is not None}
            if valid:
                best_per_benchmark[bm] = max(valid, key=lambda k: valid[k])

        def avg_score(r: Dict) -> float:
            scores = [v for v in r["benchmark_scores"].values() if v is not None]
            return sum(scores) / len(scores) if scores else 0.0

        overall_ranking = sorted(
            [r["run_id"] for r in runs], key=lambda rid: avg_score(next(r for r in runs if r["run_id"] == rid)), reverse=True
        )

        return {
            "runs": runs,
            "benchmark_comparison": benchmark_comparison,
            "best_per_benchmark": best_per_benchmark,
            "overall_ranking": overall_ranking,
        }


_tracker: Optional[ExperimentTracker] = None


def get_tracker() -> ExperimentTracker:
    global _tracker
    if _tracker is None:
        _tracker = ExperimentTracker()
    return _tracker
