"""Experiment tracking ORM models (Phase 17)."""

import uuid
from datetime import datetime

from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text
from sqlalchemy.dialects.postgresql import UUID

from db.database import Base


class ExperimentRun(Base):
    __tablename__ = "experiment_runs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(String(500), nullable=False)
    description = Column(Text, default="")
    # Configuration
    prompt_version = Column(String(100), default="")
    retrieval_strategy = Column(String(100), default="hybrid")
    embedding_model = Column(String(200), default="")
    reranker = Column(String(200), default="")
    selected_model = Column(String(200), default="")
    chunk_size = Column(Integer, default=512)
    graph_weighting = Column(Float, default=0.5)
    # Results (JSON stored as Text, parsed in tracker)
    benchmark_scores_json = Column("benchmark_scores", Text, default="{}")
    latency_ms = Column(Float, default=0.0)
    memory_usage_mb = Column(Float, default=0.0)
    # Metadata
    tags_json = Column("tags", Text, default="[]")
    notes = Column(Text, default="")
    status = Column(String(50), default="running")
    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
