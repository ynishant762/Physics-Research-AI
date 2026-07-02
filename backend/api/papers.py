"""Papers API routes."""
from fastapi import APIRouter, Depends, Query
from typing import Optional
import uuid
from db.database import get_db, Paper
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

router = APIRouter()


@router.get("/")
async def list_papers(
    project_id: Optional[str] = Query(None),
    source: Optional[str] = Query(None),
    limit: int = Query(50),
    db: AsyncSession = Depends(get_db),
):
    q = select(Paper).order_by(Paper.created_at.desc()).limit(limit)
    if project_id:
        q = q.where(Paper.project_id == uuid.UUID(project_id))
    if source:
        q = q.where(Paper.source == source)
    result = await db.execute(q)
    papers = result.scalars().all()
    return [
        {
            "id": str(p.id),
            "title": p.title,
            "authors": p.authors,
            "abstract": (p.abstract or "")[:300],
            "year": p.year,
            "source": p.source,
            "doi": p.doi,
            "url": p.url,
            "citations": p.citations,
            "venue": p.venue,
        }
        for p in papers
    ]


@router.get("/{paper_id}")
async def get_paper(paper_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Paper).where(Paper.id == uuid.UUID(paper_id)))
    paper = result.scalar_one_or_none()
    if not paper:
        from fastapi import HTTPException
        raise HTTPException(404, "Paper not found")
    return {
        "id": str(paper.id),
        "title": paper.title,
        "abstract": paper.abstract,
        "full_text": (paper.full_text or "")[:3000],
        "authors": paper.authors,
        "year": paper.year,
        "doi": paper.doi,
        "url": paper.url,
        "source": paper.source,
        "extracted_concepts": paper.extracted_concepts,
        "extracted_methods": paper.extracted_methods,
    }
