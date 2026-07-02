"""Research Notebook — automatic research artifact storage (Phase 23)."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from loguru import logger
from sqlalchemy import or_, select

from db.database import AsyncSessionLocal
from notebook.models import NotebookEntryRecord


class EntryType(str, Enum):
    QUESTION = "question"
    PAPER = "paper"
    SIMULATION = "simulation"
    DISCOVERY = "discovery"
    HYPOTHESIS = "hypothesis"
    FAILED_ATTEMPT = "failed_attempt"
    CITATION = "citation"
    GENERATED_IDEA = "generated_idea"
    EQUATION = "equation"
    DERIVATION = "derivation"
    NOTE = "note"


@dataclass
class NotebookEntry:
    entry_id: str
    entry_type: EntryType
    title: str
    content: str
    project_id: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    references: List[str] = field(default_factory=list)
    parent_entry_id: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    is_archived: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "entry_type": self.entry_type.value,
            "title": self.title,
            "content": self.content,
            "project_id": self.project_id,
            "tags": self.tags,
            "metadata": self.metadata,
            "references": self.references,
            "parent_entry_id": self.parent_entry_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "is_archived": self.is_archived,
        }


def _row_to_entry(row: NotebookEntryRecord) -> NotebookEntry:
    return NotebookEntry(
        entry_id=str(row.id),
        entry_type=EntryType(row.entry_type),
        title=row.title or "",
        content=row.content,
        project_id=row.project_id,
        tags=json.loads(row.tags_json or "[]"),
        metadata=json.loads(row.metadata_json or "{}"),
        references=json.loads(row.references_json or "[]"),
        parent_entry_id=row.parent_entry_id,
        created_at=row.created_at.isoformat() if row.created_at else "",
        updated_at=row.updated_at.isoformat() if row.updated_at else "",
        is_archived=row.is_archived or False,
    )


class ResearchNotebook:
    """Stores and searches research notebook entries."""

    async def _ensure_table(self) -> None:
        from db.database import Base, engine
        from notebook.models import NotebookEntryRecord  # noqa
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
        except Exception as exc:
            logger.warning(f"[notebook] Table ensure failed: {exc}")

    async def add_entry(
        self,
        entry_type: EntryType,
        title: str,
        content: str,
        project_id: Optional[str] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict] = None,
        references: Optional[List[str]] = None,
        parent_entry_id: Optional[str] = None,
    ) -> NotebookEntry:
        await self._ensure_table()
        row = NotebookEntryRecord(
            entry_type=entry_type.value,
            title=title,
            content=content,
            project_id=project_id,
            tags_json=json.dumps(tags or []),
            metadata_json=json.dumps(metadata or {}),
            references_json=json.dumps(references or []),
            parent_entry_id=parent_entry_id,
        )
        async with AsyncSessionLocal() as session:
            session.add(row)
            await session.commit()
            await session.refresh(row)
        entry = _row_to_entry(row)
        logger.debug(f"[notebook] Added {entry_type.value} entry '{title[:40]}'")
        return entry

    async def get_entry(self, entry_id: str) -> Optional[NotebookEntry]:
        async with AsyncSessionLocal() as session:
            row = await session.get(NotebookEntryRecord, uuid.UUID(entry_id))
            return _row_to_entry(row) if row else None

    async def update_entry(
        self,
        entry_id: str,
        content: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> Optional[NotebookEntry]:
        async with AsyncSessionLocal() as session:
            row = await session.get(NotebookEntryRecord, uuid.UUID(entry_id))
            if row is None:
                return None
            if content is not None:
                row.content = content
            if tags is not None:
                row.tags_json = json.dumps(tags)
            row.updated_at = datetime.utcnow()
            await session.commit()
            await session.refresh(row)
            return _row_to_entry(row)

    async def search(
        self,
        query: Optional[str] = None,
        entry_type: Optional[EntryType] = None,
        project_id: Optional[str] = None,
        tags: Optional[List[str]] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[NotebookEntry]:
        async with AsyncSessionLocal() as session:
            stmt = select(NotebookEntryRecord).where(
                NotebookEntryRecord.is_archived == False
            ).order_by(NotebookEntryRecord.created_at.desc()).limit(limit * 3).offset(offset)

            if entry_type:
                stmt = stmt.where(NotebookEntryRecord.entry_type == entry_type.value)
            if project_id:
                stmt = stmt.where(NotebookEntryRecord.project_id == project_id)

            result = await session.execute(stmt)
            rows = result.scalars().all()

        entries = [_row_to_entry(r) for r in rows]

        if query:
            ql = query.lower()
            entries = [e for e in entries if ql in e.title.lower() or ql in e.content.lower()]
        if tags:
            tag_set = set(tags)
            entries = [e for e in entries if tag_set.intersection(e.tags)]
        if date_from:
            entries = [e for e in entries if e.created_at >= date_from]
        if date_to:
            entries = [e for e in entries if e.created_at <= date_to]

        return entries[:limit]

    async def get_by_project(self, project_id: str) -> List[NotebookEntry]:
        return await self.search(project_id=project_id, limit=200)

    async def archive(self, entry_id: str) -> bool:
        async with AsyncSessionLocal() as session:
            row = await session.get(NotebookEntryRecord, uuid.UUID(entry_id))
            if row is None:
                return False
            row.is_archived = True
            await session.commit()
            return True

    async def get_related(self, entry_id: str) -> List[NotebookEntry]:
        entry = await self.get_entry(entry_id)
        if entry is None:
            return []
        async with AsyncSessionLocal() as session:
            stmt = select(NotebookEntryRecord).where(
                or_(
                    NotebookEntryRecord.parent_entry_id == entry_id,
                    NotebookEntryRecord.id == uuid.UUID(entry.parent_entry_id)
                    if entry.parent_entry_id else False,
                )
            ).limit(20)
            result = await session.execute(stmt)
            return [_row_to_entry(r) for r in result.scalars().all()]

    async def stats(self, project_id: Optional[str] = None) -> Dict[str, Any]:
        entries = await self.search(project_id=project_id, limit=1000)
        by_type: Dict[str, int] = {}
        for e in entries:
            k = e.entry_type.value
            by_type[k] = by_type.get(k, 0) + 1
        return {
            "total_entries": len(entries),
            "by_type": by_type,
            "project_id": project_id,
        }


_notebook: Optional[ResearchNotebook] = None


def get_notebook() -> ResearchNotebook:
    global _notebook
    if _notebook is None:
        _notebook = ResearchNotebook()
    return _notebook
