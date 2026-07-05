"""Papers API routes — merges SQL (uploaded) and ChromaDB (agent-ingested) papers."""
from fastapi import APIRouter, Depends, Query, Request
from typing import Optional
import uuid
from db.database import get_db, Paper
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

router = APIRouter()


@router.get("/")
async def list_papers(
    request: Request,
    project_id: Optional[str] = Query(None),
    source: Optional[str] = Query(None),
    limit: int = Query(100),
    db: AsyncSession = Depends(get_db),
):
    # ── 1. SQL papers (manual uploads / project-linked) ───────────────────────
    q = select(Paper).order_by(Paper.created_at.desc()).limit(limit)
    if project_id:
        q = q.where(Paper.project_id == uuid.UUID(project_id))
    if source:
        q = q.where(Paper.source == source)
    result = await db.execute(q)
    sql_papers = result.scalars().all()

    seen_titles: set[str] = set()
    papers_out = []

    for p in sql_papers:
        norm = (p.title or "").strip().lower()
        seen_titles.add(norm)
        papers_out.append({
            "id": str(p.id),
            "title": p.title,
            "authors": p.authors or [],
            "abstract": (p.abstract or "")[:400],
            "year": p.year,
            "source": p.source,
            "doi": p.doi,
            "url": p.url,
            "citations": p.citations,
            "venue": p.venue,
        })

    # ── 2. ChromaDB papers (background ingester / search agent) ───────────────
    # Skip when filtering by project_id — ChromaDB has no project scope.
    if not project_id:
        vector_store = getattr(request.app.state, "vector_store", None)
        if vector_store:
            chroma_papers = await vector_store.list_papers(limit=max(limit, 300))
            for cp in chroma_papers:
                title_norm = cp["title"].strip().lower()
                if not title_norm or title_norm in seen_titles:
                    continue
                if source and cp["source"] != source:
                    continue
                seen_titles.add(title_norm)

                # Abstract: document text is "title\n\nabstract" or "title abstract"
                doc = cp["document"]
                title = cp["title"]
                if doc.startswith(title):
                    abstract = doc[len(title):].lstrip("\n .")
                else:
                    abstract = doc

                # Authors stored as comma-joined string
                authors_raw = cp["authors"]
                authors = (
                    [a.strip() for a in authors_raw.split(",") if a.strip()]
                    if authors_raw else []
                )

                year_raw = cp["year"]
                year = int(year_raw) if year_raw and str(year_raw).isdigit() else None

                papers_out.append({
                    "id": cp["id"],
                    "title": cp["title"],
                    "authors": authors,
                    "abstract": abstract[:400],
                    "year": year,
                    "source": cp["source"] or "arxiv",
                    "doi": None,
                    "url": cp["url"] or None,
                    "citations": None,
                    "venue": None,
                })

    return papers_out[:limit]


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
