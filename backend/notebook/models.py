"""Research Notebook ORM models (Phase 23)."""

import uuid
from datetime import datetime

from sqlalchemy import Boolean, Column, DateTime, String, Text
from sqlalchemy.dialects.postgresql import UUID

from db.database import Base


class NotebookEntryRecord(Base):
    __tablename__ = "notebook_entries"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id = Column(String(500))
    entry_type = Column(String(100), nullable=False)
    title = Column(String(1000), default="")
    content = Column(Text, nullable=False)
    tags_json = Column("tags", Text, default="[]")
    metadata_json = Column("metadata", Text, default="{}")
    references_json = Column("references", Text, default="[]")
    parent_entry_id = Column(String(500))
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow)
    is_archived = Column(Boolean, default=False)
