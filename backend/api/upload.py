"""Upload API — handles paper and experimental data uploads."""

from fastapi import APIRouter, UploadFile, File, Form, Depends, HTTPException
from fastapi.responses import JSONResponse
import asyncio
import os
import uuid
import aiofiles
from pathlib import Path
from typing import Optional
from loguru import logger

from db.database import get_db, Paper, ExperimentalData
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from utils.parsers import parse_pdf, parse_experimental_data

router = APIRouter()
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "/app/uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


@router.post("/paper")
async def upload_paper(
    file: UploadFile = File(...),
    project_id: Optional[str] = Form(None),
    title: Optional[str] = Form(None),
    db: AsyncSession = Depends(get_db),
):
    """Upload a research paper PDF."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(400, "Only PDF files supported")

    file_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_DIR, f"{file_id}.pdf")

    async with aiofiles.open(file_path, "wb") as f:
        content = await file.read()
        await f.write(content)

    # Parse off the event loop — parse_pdf is CPU/IO-bound synchronous work
    parsed = await asyncio.to_thread(parse_pdf, file_path)
    paper_title = title or parsed.get("title") or file.filename

    # Save to DB
    paper = Paper(
        id=uuid.UUID(file_id),
        project_id=uuid.UUID(project_id) if project_id else None,
        title=paper_title,
        abstract=parsed.get("abstract", "")[:2000],
        full_text=parsed.get("full_text", "")[:10000],
        source="upload",
        file_path=file_path,
    )
    db.add(paper)
    await db.commit()
    await db.refresh(paper)

    return {
        "id": str(paper.id),
        "title": paper_title,
        "abstract": paper.abstract[:300],
        "page_count": parsed.get("page_count", 0),
        "file_path": file_path,
        "status": "uploaded",
    }


@router.post("/experimental-data")
async def upload_experimental_data(
    file: UploadFile = File(...),
    project_id: Optional[str] = Form(None),
    description: Optional[str] = Form(""),
    db: AsyncSession = Depends(get_db),
):
    """Upload experimental data (CSV, JSON, image, etc.)."""
    file_id = str(uuid.uuid4())
    ext = Path(file.filename).suffix.lower()
    file_path = os.path.join(UPLOAD_DIR, f"{file_id}{ext}")

    async with aiofiles.open(file_path, "wb") as f:
        content = await file.read()
        await f.write(content)

    parsed = await asyncio.to_thread(parse_experimental_data, file_path)

    exp_data = ExperimentalData(
        project_id=uuid.UUID(project_id) if project_id else None,
        file_path=file_path,
        file_type=ext,
        description=description,
        parsed_data=parsed.get("data") if not isinstance(parsed.get("data"), str) else None,
        statistical_summary=parsed.get("summary"),
    )
    db.add(exp_data)
    await db.commit()
    await db.refresh(exp_data)

    return {
        "id": str(exp_data.id),
        "file_type": ext,
        "summary": parsed.get("summary", {}),
        "columns": parsed.get("columns", []),
        "status": "uploaded",
    }


@router.post("/index-paper/{paper_id}")
async def index_paper(
    paper_id: str,
    db: AsyncSession = Depends(get_db),
    request=None,
):
    """Trigger indexing of an uploaded paper into vector store."""
    result = await db.execute(select(Paper).where(Paper.id == uuid.UUID(paper_id)))
    paper = result.scalar_one_or_none()
    if not paper:
        raise HTTPException(404, "Paper not found")

    # Lazy import to avoid circular dep
    from main import app
    reader = __import__("agents.reader", fromlist=["ReaderAgent"]).ReaderAgent(
        app.state.vector_store, app.state.graph_store
    )
    result = await reader.process_pdf(
        paper.file_path,
        metadata={"id": str(paper.id), "title": paper.title},
    )
    paper.embeddings_indexed = True
    paper.graph_indexed = True
    await db.commit()

    return {"status": "indexed", "chunks": result}
