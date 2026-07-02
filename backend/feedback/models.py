"""Feedback ORM models (Phase 25)."""

import uuid
from datetime import datetime

from sqlalchemy import Boolean, Column, DateTime, Integer, String, Text
from sqlalchemy.dialects.postgresql import UUID

from db.database import Base


class FeedbackRecord(Base):
    __tablename__ = "feedback_records"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    request_id = Column(String(500))
    response_id = Column(String(500))
    agent_name = Column(String(200))
    task_type = Column(String(200))
    correctness = Column(Integer)       # 1-5
    completeness = Column(Integer)      # 1-5
    clarity = Column(Integer)           # 1-5
    citation_quality = Column(Integer)  # 1-5
    teaching_quality = Column(Integer)  # 1-5
    hallucination_flag = Column(Boolean, default=False)
    comment = Column(Text, default="")
    metadata_json = Column("metadata", Text, default="{}")
    created_at = Column(DateTime, default=datetime.utcnow)
