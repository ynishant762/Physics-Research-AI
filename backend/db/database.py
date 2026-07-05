"""Database initialization and session management."""

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy import Column, String, DateTime, Text, JSON, Float, Integer, ForeignKey, Boolean, Index
from sqlalchemy.dialects.postgresql import UUID
import uuid
from datetime import datetime
import os

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://research:research123@localhost:5432/researchdb"
).replace("postgresql://", "postgresql+asyncpg://")


engine = create_async_engine(DATABASE_URL, echo=False, pool_pre_ping=True)
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


class Base(DeclarativeBase):
    pass


# ─── Models ───────────────────────────────────────────────────────────────────

class Project(Base):
    __tablename__ = "projects"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(String(255), nullable=False)
    description = Column(Text)
    topic = Column(String(500))
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    metadata_ = Column("metadata", JSON, default=dict)


class Paper(Base):
    __tablename__ = "papers"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id = Column(UUID(as_uuid=True), ForeignKey("projects.id"), nullable=True)
    title = Column(String(1000), nullable=False)
    authors = Column(JSON, default=list)
    abstract = Column(Text)
    full_text = Column(Text)
    doi = Column(String(255))
    arxiv_id = Column(String(100))
    url = Column(String(2000))
    year = Column(Integer)
    venue = Column(String(500))
    citations = Column(Integer, default=0)
    source = Column(String(50))  # arxiv, semantic_scholar, upload, etc.
    file_path = Column(String(1000))
    extracted_concepts = Column(JSON, default=list)
    extracted_methods = Column(JSON, default=list)
    extracted_claims = Column(JSON, default=list)
    embeddings_indexed = Column(Boolean, default=False)
    graph_indexed = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class ResearchTask(Base):
    __tablename__ = "research_tasks"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id = Column(UUID(as_uuid=True), ForeignKey("projects.id"))
    task_type = Column(String(100))  # literature_review, hypothesis, paper_write, etc.
    status = Column(String(50), default="pending")  # pending, running, done, failed
    input_data = Column(JSON)
    output_data = Column(JSON)
    agent_log = Column(JSON, default=list)
    confidence_score = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime)


class Hypothesis(Base):
    __tablename__ = "hypotheses"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id = Column(UUID(as_uuid=True), ForeignKey("projects.id"))
    text = Column(Text, nullable=False)
    novelty_score = Column(Float)
    feasibility_score = Column(Float)
    impact_score = Column(Float)
    supporting_papers = Column(JSON, default=list)
    contradicting_papers = Column(JSON, default=list)
    status = Column(String(50), default="proposed")
    created_at = Column(DateTime, default=datetime.utcnow)


class ResearchReport(Base):
    __tablename__ = "research_reports"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id = Column(UUID(as_uuid=True), ForeignKey("projects.id"))
    report_type = Column(String(100))  # literature_review, full_paper, proposal
    title = Column(String(1000))
    content_markdown = Column(Text)
    content_latex = Column(Text)
    references = Column(JSON, default=list)
    plagiarism_score = Column(Float)
    reviewer_comments = Column(JSON, default=list)
    created_at = Column(DateTime, default=datetime.utcnow)


class ExperimentalData(Base):
    __tablename__ = "experimental_data"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id = Column(UUID(as_uuid=True), ForeignKey("projects.id"))
    file_path = Column(String(1000))
    file_type = Column(String(50))
    description = Column(Text)
    parsed_data = Column(JSON)
    statistical_summary = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)


# ─── Knowledge Graph Extension Models ────────────────────────────────────────

class Equation(Base):
    __tablename__ = "equations"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    paper_id = Column(String(200), nullable=False, index=True)
    latex = Column(Text, nullable=False)
    sympy_form = Column(Text, nullable=True)
    variables = Column(JSON, default=dict)      # {symbol: description}
    physical_domain = Column(String(200), nullable=True)
    equation_type = Column(String(50), nullable=True)
    context = Column(Text, nullable=True)
    complexity_score = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("ix_equations_paper_type", "paper_id", "equation_type"),
        Index("ix_equations_domain", "physical_domain"),
    )


class Claim(Base):
    __tablename__ = "claims"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    paper_id = Column(String(200), nullable=False, index=True)
    paper_title = Column(String(1000), nullable=True)
    claim_text = Column(Text, nullable=False)
    claim_type = Column(String(50), nullable=True)   # measurement, prediction, observation, theoretical
    confidence = Column(Float, default=0.5)
    numerical_value = Column(String(200), nullable=True)
    units = Column(String(100), nullable=True)
    conditions = Column(JSON, default=list)
    year = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("ix_claims_paper_type", "paper_id", "claim_type"),
        Index("ix_claims_year", "year"),
    )


class Contradiction(Base):
    __tablename__ = "contradictions"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    paper_a_id = Column(String(200), nullable=False, index=True)
    paper_b_id = Column(String(200), nullable=False, index=True)
    claim_a_text = Column(Text, nullable=True)
    claim_b_text = Column(Text, nullable=True)
    topic = Column(String(500), nullable=True, index=True)
    severity = Column(Float, default=0.5)
    context = Column(Text, nullable=True)
    resolved = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("ix_contradictions_topic_severity", "topic", "severity"),
        Index("ix_contradictions_resolved", "resolved"),
    )


class KnowledgeEvolution(Base):
    __tablename__ = "knowledge_evolution"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    topic = Column(String(500), nullable=False, index=True)
    concept = Column(String(200), nullable=True)
    year = Column(Integer, nullable=True)
    consensus_description = Column(Text, nullable=True)
    source_paper_id = Column(String(200), nullable=True)
    change_type = Column(String(50), nullable=True)   # refinement, revision, paradigm_shift, new_finding
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("ix_knowledge_evolution_topic_year", "topic", "year"),
        Index("ix_knowledge_evolution_change_type", "change_type"),
    )


# ─── Composite indexes on existing tables ────────────────────────────────────
# Defined here (not inside the class) so they work with existing tables that
# were created before SQLAlchemy knew about these indexes.

_papers_idx_source_year = Index(
    "ix_papers_source_year", Paper.__table__.c.source, Paper.__table__.c.year
)
_papers_idx_embeddings = Index(
    "ix_papers_embeddings_indexed", Paper.__table__.c.embeddings_indexed
)
_hypotheses_idx_status = Index(
    "ix_hypotheses_status", Hypothesis.__table__.c.status
)


# ─── Init ─────────────────────────────────────────────────────────────────────

async def init_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_db():
    async with AsyncSessionLocal() as session:
        yield session
