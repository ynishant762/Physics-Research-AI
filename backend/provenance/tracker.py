"""Provenance tracker — traces every generated statement to its source (Phase 18)."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from loguru import logger
from sqlalchemy import select, or_

from db.database import AsyncSessionLocal
from provenance.models import ProvenanceRecord


@dataclass
class StatementProvenance:
    statement_id: str
    statement_text: str
    source_paper_id: Optional[str] = None
    source_paper_title: Optional[str] = None
    source_paragraph: Optional[str] = None
    source_page: Optional[int] = None
    source_equation: Optional[str] = None
    reasoning_chain: List[str] = field(default_factory=list)
    agent_name: str = ""
    request_id: Optional[str] = None
    confidence: float = 1.0
    retrieval_score: float = 0.0
    verification_score: float = 0.0
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "statement_id": self.statement_id,
            "statement_text": self.statement_text,
            "source_paper_id": self.source_paper_id,
            "source_paper_title": self.source_paper_title,
            "source_paragraph": self.source_paragraph,
            "source_page": self.source_page,
            "source_equation": self.source_equation,
            "reasoning_chain": self.reasoning_chain,
            "agent_name": self.agent_name,
            "request_id": self.request_id,
            "confidence": self.confidence,
            "retrieval_score": self.retrieval_score,
            "verification_score": self.verification_score,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "StatementProvenance":
        return cls(
            statement_id=d.get("statement_id", ""),
            statement_text=d.get("statement_text", ""),
            source_paper_id=d.get("source_paper_id"),
            source_paper_title=d.get("source_paper_title"),
            source_paragraph=d.get("source_paragraph"),
            source_page=d.get("source_page"),
            source_equation=d.get("source_equation"),
            reasoning_chain=d.get("reasoning_chain", []),
            agent_name=d.get("agent_name", ""),
            request_id=d.get("request_id"),
            confidence=d.get("confidence", 1.0),
            retrieval_score=d.get("retrieval_score", 0.0),
            verification_score=d.get("verification_score", 0.0),
            tags=d.get("tags", []),
        )


def _statement_id(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def _row_to_prov(row: ProvenanceRecord) -> StatementProvenance:
    return StatementProvenance(
        statement_id=row.statement_id,
        statement_text=row.statement_text,
        source_paper_id=row.source_paper_id,
        source_paper_title=row.source_paper_title,
        source_paragraph=row.source_paragraph,
        source_page=row.source_page,
        source_equation=row.source_equation,
        reasoning_chain=json.loads(row.reasoning_chain_json or "[]"),
        agent_name=row.agent_name or "",
        request_id=row.request_id,
        confidence=row.confidence or 1.0,
        retrieval_score=row.retrieval_score or 0.0,
        verification_score=row.verification_score or 0.0,
        tags=json.loads(row.tags_json or "[]"),
    )


class ProvenanceStore:
    """Persists provenance records to PostgreSQL."""

    async def _ensure_table(self) -> None:
        from db.database import Base, engine
        from provenance.models import ProvenanceRecord  # noqa
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
        except Exception as exc:
            logger.warning(f"[provenance] Table ensure failed: {exc}")

    async def save(self, prov: StatementProvenance) -> str:
        await self._ensure_table()
        row = ProvenanceRecord(
            statement_id=prov.statement_id,
            statement_text=prov.statement_text,
            source_paper_id=prov.source_paper_id,
            source_paper_title=prov.source_paper_title,
            source_paragraph=prov.source_paragraph,
            source_page=prov.source_page,
            source_equation=prov.source_equation,
            reasoning_chain_json=json.dumps(prov.reasoning_chain),
            agent_name=prov.agent_name,
            request_id=prov.request_id,
            confidence=prov.confidence,
            retrieval_score=prov.retrieval_score,
            verification_score=prov.verification_score,
            tags_json=json.dumps(prov.tags),
        )
        async with AsyncSessionLocal() as session:
            session.add(row)
            await session.commit()
        return prov.statement_id

    async def get(self, statement_id: str) -> Optional[StatementProvenance]:
        async with AsyncSessionLocal() as session:
            stmt = select(ProvenanceRecord).where(
                ProvenanceRecord.statement_id == statement_id
            ).limit(1)
            result = await session.execute(stmt)
            row = result.scalar_one_or_none()
            return _row_to_prov(row) if row else None

    async def get_by_request(self, request_id: str) -> List[StatementProvenance]:
        async with AsyncSessionLocal() as session:
            stmt = select(ProvenanceRecord).where(
                ProvenanceRecord.request_id == request_id
            ).order_by(ProvenanceRecord.created_at)
            result = await session.execute(stmt)
            return [_row_to_prov(r) for r in result.scalars().all()]

    async def search(
        self,
        text: Optional[str] = None,
        agent: Optional[str] = None,
        min_confidence: float = 0.0,
        limit: int = 50,
    ) -> List[StatementProvenance]:
        async with AsyncSessionLocal() as session:
            stmt = select(ProvenanceRecord).where(
                ProvenanceRecord.confidence >= min_confidence
            ).order_by(ProvenanceRecord.created_at.desc()).limit(limit)
            if agent:
                stmt = stmt.where(ProvenanceRecord.agent_name == agent)
            result = await session.execute(stmt)
            rows = result.scalars().all()
            if text:
                tl = text.lower()
                rows = [r for r in rows if tl in (r.statement_text or "").lower()]
            return [_row_to_prov(r) for r in rows]


class ProvenanceTracker:
    """High-level API for tracking statement provenance."""

    def __init__(self, store: Optional[ProvenanceStore] = None) -> None:
        self._store = store or ProvenanceStore()

    async def track(
        self,
        statement: str,
        source_paper_id: Optional[str] = None,
        source_paper_title: Optional[str] = None,
        source_paragraph: Optional[str] = None,
        source_page: Optional[int] = None,
        source_equation: Optional[str] = None,
        reasoning_chain: Optional[List[str]] = None,
        agent_name: str = "",
        request_id: Optional[str] = None,
        confidence: float = 1.0,
        retrieval_score: float = 0.0,
        verification_score: float = 0.0,
        tags: Optional[List[str]] = None,
    ) -> str:
        sid = _statement_id(statement)
        prov = StatementProvenance(
            statement_id=sid,
            statement_text=statement,
            source_paper_id=source_paper_id,
            source_paper_title=source_paper_title,
            source_paragraph=source_paragraph,
            source_page=source_page,
            source_equation=source_equation,
            reasoning_chain=reasoning_chain or [],
            agent_name=agent_name,
            request_id=request_id,
            confidence=confidence,
            retrieval_score=retrieval_score,
            verification_score=verification_score,
            tags=tags or [],
        )
        await self._store.save(prov)
        logger.debug(f"[provenance] Tracked statement {sid[:8]} agent={agent_name}")
        return sid

    async def inspect(self, statement_id: str) -> Optional[StatementProvenance]:
        return await self._store.get(statement_id)

    async def get_request_provenance(self, request_id: str) -> List[StatementProvenance]:
        return await self._store.get_by_request(request_id)

    async def annotate_text(
        self, text: str, provenance_map: Dict[str, str]
    ) -> str:
        for phrase, sid in provenance_map.items():
            text = text.replace(phrase, f"{phrase}[prov:{sid[:8]}]")
        return text


_tracker: Optional[ProvenanceTracker] = None


def get_provenance_tracker() -> ProvenanceTracker:
    global _tracker
    if _tracker is None:
        _tracker = ProvenanceTracker(ProvenanceStore())
    return _tracker
