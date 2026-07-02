"""Provenance ORM models (Phase 18)."""

import uuid
from datetime import datetime

from sqlalchemy import Column, DateTime, Float, Integer, String, Text
from sqlalchemy.dialects.postgresql import UUID

from db.database import Base


class ProvenanceRecord(Base):
    __tablename__ = "provenance_records"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    statement_id = Column(String(64), nullable=False, index=True)  # md5 hash
    statement_text = Column(Text, nullable=False)
    source_paper_id = Column(String(500))
    source_paper_title = Column(String(1000))
    source_paragraph = Column(Text)
    source_page = Column(Integer)
    source_equation = Column(String(500))
    reasoning_chain_json = Column("reasoning_chain", Text, default="[]")
    agent_name = Column(String(200))
    request_id = Column(String(500), index=True)
    confidence = Column(Float, default=1.0)
    retrieval_score = Column(Float, default=0.0)
    verification_score = Column(Float, default=0.0)
    tags_json = Column("tags", Text, default="[]")
    created_at = Column(DateTime, default=datetime.utcnow)
