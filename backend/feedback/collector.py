"""Feedback collector — stores user ratings on agent responses (Phase 25)."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from loguru import logger
from sqlalchemy import select

from db.database import AsyncSessionLocal
from feedback.models import FeedbackRecord


class FeedbackDimension(str, Enum):
    CORRECTNESS = "correctness"
    COMPLETENESS = "completeness"
    CLARITY = "clarity"
    CITATION_QUALITY = "citation_quality"
    TEACHING_QUALITY = "teaching_quality"


@dataclass
class FeedbackSubmission:
    request_id: str
    response_id: str
    agent_name: str = ""
    task_type: str = ""
    correctness: Optional[int] = None
    completeness: Optional[int] = None
    clarity: Optional[int] = None
    citation_quality: Optional[int] = None
    teaching_quality: Optional[int] = None
    hallucination_flag: bool = False
    comment: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


def _row_to_dict(row: FeedbackRecord) -> Dict[str, Any]:
    return {
        "feedback_id": str(row.id),
        "request_id": row.request_id,
        "response_id": row.response_id,
        "agent_name": row.agent_name,
        "task_type": row.task_type,
        "correctness": row.correctness,
        "completeness": row.completeness,
        "clarity": row.clarity,
        "citation_quality": row.citation_quality,
        "teaching_quality": row.teaching_quality,
        "hallucination_flag": row.hallucination_flag,
        "comment": row.comment,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


class FeedbackCollector:
    """Stores structured user feedback to PostgreSQL."""

    async def _ensure_table(self) -> None:
        from db.database import Base, engine
        from feedback.models import FeedbackRecord  # noqa
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
        except Exception as exc:
            logger.warning(f"[feedback] Table ensure failed: {exc}")

    async def submit(self, fb: FeedbackSubmission) -> str:
        await self._ensure_table()
        row = FeedbackRecord(
            request_id=fb.request_id,
            response_id=fb.response_id,
            agent_name=fb.agent_name,
            task_type=fb.task_type,
            correctness=fb.correctness,
            completeness=fb.completeness,
            clarity=fb.clarity,
            citation_quality=fb.citation_quality,
            teaching_quality=fb.teaching_quality,
            hallucination_flag=fb.hallucination_flag,
            comment=fb.comment,
            metadata_json=json.dumps(fb.metadata),
        )
        async with AsyncSessionLocal() as session:
            session.add(row)
            await session.commit()
            fid = str(row.id)
        logger.info(f"[feedback] Submitted {fid[:8]} for request {fb.request_id[:8]}")
        return fid

    async def get(self, feedback_id: str) -> Optional[Dict[str, Any]]:
        async with AsyncSessionLocal() as session:
            row = await session.get(FeedbackRecord, uuid.UUID(feedback_id))
            return _row_to_dict(row) if row else None

    async def get_by_request(self, request_id: str) -> List[Dict[str, Any]]:
        async with AsyncSessionLocal() as session:
            stmt = select(FeedbackRecord).where(FeedbackRecord.request_id == request_id)
            result = await session.execute(stmt)
            return [_row_to_dict(r) for r in result.scalars().all()]

    async def get_by_agent(self, agent_name: str, limit: int = 50) -> List[Dict[str, Any]]:
        async with AsyncSessionLocal() as session:
            stmt = select(FeedbackRecord).where(
                FeedbackRecord.agent_name == agent_name
            ).order_by(FeedbackRecord.created_at.desc()).limit(limit)
            result = await session.execute(stmt)
            return [_row_to_dict(r) for r in result.scalars().all()]

    async def aggregate(
        self,
        agent_name: Optional[str] = None,
        task_type: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> Dict[str, Any]:
        async with AsyncSessionLocal() as session:
            stmt = select(FeedbackRecord)
            if agent_name:
                stmt = stmt.where(FeedbackRecord.agent_name == agent_name)
            if task_type:
                stmt = stmt.where(FeedbackRecord.task_type == task_type)
            result = await session.execute(stmt)
            rows = result.scalars().all()

        if not rows:
            return {
                "total_feedback": 0,
                "avg_correctness": None,
                "avg_completeness": None,
                "avg_clarity": None,
                "avg_citation_quality": None,
                "avg_teaching_quality": None,
                "hallucination_rate": 0.0,
            }

        def _avg(field_name: str) -> Optional[float]:
            vals = [getattr(r, field_name) for r in rows if getattr(r, field_name) is not None]
            return round(sum(vals) / len(vals), 2) if vals else None

        hallu_count = sum(1 for r in rows if r.hallucination_flag)
        return {
            "total_feedback": len(rows),
            "avg_correctness": _avg("correctness"),
            "avg_completeness": _avg("completeness"),
            "avg_clarity": _avg("clarity"),
            "avg_citation_quality": _avg("citation_quality"),
            "avg_teaching_quality": _avg("teaching_quality"),
            "hallucination_rate": round(hallu_count / len(rows), 4),
            "hallucination_count": hallu_count,
        }


_collector: Optional[FeedbackCollector] = None


def get_feedback_collector() -> FeedbackCollector:
    global _collector
    if _collector is None:
        _collector = FeedbackCollector()
    return _collector
