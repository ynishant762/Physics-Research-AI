"""REST API for the Automated Reproducibility Engine (ARE).

Endpoints:
  POST /api/reproducibility/run          — start a run (paper_id or upload)
  GET  /api/reproducibility/{run_id}     — get run status + report
  GET  /api/reproducibility/list         — list all runs (most recent first)
  POST /api/reproducibility/{run_id}/retry — re-trigger a failed run
  DELETE /api/reproducibility/{run_id}   — delete a run record
"""

import asyncio
import uuid
from typing import Any, Dict, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, UploadFile, File, Form
from pydantic import BaseModel
from loguru import logger
from sqlalchemy import text as sa_text

from db.database import AsyncSessionLocal
from agents.reproducibility.engine import get_are_engine, _ensure_table, _dc_to_dict
from agents.reproducibility.schema import ReproducibilityReport

import json, os, tempfile

router = APIRouter()


# ── Request / Response models ─────────────────────────────────────────────────

class RunRequest(BaseModel):
    paper_id: Optional[str] = None
    arxiv_id: Optional[str] = None
    title: Optional[str]    = None
    year: Optional[int]     = None


class RunResponse(BaseModel):
    run_id: str
    status: str
    message: str


# ── Helpers ───────────────────────────────────────────────────────────────────

async def _fetch_run(run_id: str) -> Optional[Dict]:
    await _ensure_table()
    async with AsyncSessionLocal() as session:
        row = (await session.execute(
            sa_text("""
                SELECT run_id, paper_id, paper_title, status, stage,
                       score, overall_status, report, error,
                       created_at, updated_at
                FROM reproducibility_runs
                WHERE run_id = :rid
            """),
            {"rid": run_id},
        )).fetchone()
    if not row:
        return None
    return {
        "run_id":         row[0],
        "paper_id":       row[1],
        "paper_title":    row[2],
        "status":         row[3],
        "stage":          row[4],
        "score":          row[5],
        "overall_status": row[6],
        "report":         json.loads(row[7]) if row[7] else None,
        "error":          row[8],
        "created_at":     str(row[9]),
        "updated_at":     str(row[10]),
    }


async def _resolve_pdf_path(
    paper_id: str, arxiv_id: Optional[str]
) -> Optional[str]:
    """Try to find an already-uploaded PDF for this paper_id."""
    upload_dir = os.path.join(os.getcwd(), "uploads")
    for ext in [".pdf"]:
        candidate = os.path.join(upload_dir, f"{paper_id}{ext}")
        if os.path.isfile(candidate):
            return candidate
    return None


async def _run_pipeline(run_id: str, paper_id: str, pdf_path: str, metadata: dict,
                         request: Request) -> None:
    """Background task that executes the ARE pipeline."""
    try:
        ws_manager  = getattr(request.app.state, "ws_manager",  None)
        graph_store = getattr(request.app.state, "graph_store", None)
        engine = get_are_engine(ws_manager=ws_manager, graph_store=graph_store)
        await engine.run(run_id=run_id, paper_id=paper_id,
                         pdf_path=pdf_path, metadata=metadata)
    except Exception as exc:
        logger.error(f"[ARE API] background run {run_id} failed: {exc}")


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/run", response_model=RunResponse)
async def start_run(
    background_tasks: BackgroundTasks,
    request: Request,
    paper_id: Optional[str] = Form(None),
    arxiv_id: Optional[str] = Form(None),
    title: Optional[str]    = Form(None),
    year: Optional[int]     = Form(None),
    file: Optional[UploadFile] = File(None),
) -> RunResponse:
    """Start an ARE run. Accepts either a paper_id (already indexed) or a PDF upload."""
    run_id   = str(uuid.uuid4())[:12]
    pid      = paper_id or arxiv_id or run_id
    metadata = {"title": title or "", "year": year, "arxiv_id": arxiv_id}

    pdf_path: Optional[str] = None

    if file is not None:
        # Save the uploaded PDF to a temp file
        suffix = ".pdf"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(await file.read())
        tmp.flush()
        tmp.close()
        pdf_path = tmp.name
        if not title:
            metadata["title"] = file.filename or ""
    elif pid:
        pdf_path = await _resolve_pdf_path(pid, arxiv_id)

    if not pdf_path:
        raise HTTPException(
            status_code=422,
            detail="Provide a PDF file upload or a paper_id that has an indexed PDF.",
        )

    background_tasks.add_task(
        _run_pipeline, run_id, pid, pdf_path, metadata, request
    )

    return RunResponse(
        run_id=run_id,
        status="queued",
        message=f"ARE run {run_id} queued. Poll GET /api/reproducibility/{run_id} for status.",
    )


@router.post("/run/json", response_model=RunResponse)
async def start_run_json(
    req: RunRequest,
    background_tasks: BackgroundTasks,
    request: Request,
) -> RunResponse:
    """Start a run from a JSON body (no file upload)."""
    run_id   = str(uuid.uuid4())[:12]
    pid      = req.paper_id or req.arxiv_id or run_id
    metadata = {"title": req.title or "", "year": req.year, "arxiv_id": req.arxiv_id}

    pdf_path = await _resolve_pdf_path(pid, req.arxiv_id)
    if not pdf_path:
        raise HTTPException(
            status_code=422,
            detail=f"No PDF found for paper_id='{pid}'. Upload via POST /api/reproducibility/run.",
        )

    background_tasks.add_task(
        _run_pipeline, run_id, pid, pdf_path, metadata, request
    )
    return RunResponse(run_id=run_id, status="queued",
                       message=f"ARE run {run_id} queued.")


@router.get("/list")
async def list_runs(limit: int = 20, offset: int = 0) -> Dict[str, Any]:
    """Return the most recent ARE runs."""
    await _ensure_table()
    async with AsyncSessionLocal() as session:
        rows = (await session.execute(
            sa_text("""
                SELECT run_id, paper_id, paper_title, status, stage,
                       score, overall_status, error, created_at, updated_at
                FROM reproducibility_runs
                ORDER BY created_at DESC
                LIMIT :lim OFFSET :off
            """),
            {"lim": limit, "off": offset},
        )).fetchall()
    runs = [
        {
            "run_id":         r[0],
            "paper_id":       r[1],
            "paper_title":    r[2],
            "status":         r[3],
            "stage":          r[4],
            "score":          r[5],
            "overall_status": r[6],
            "error":          r[7],
            "created_at":     str(r[8]),
            "updated_at":     str(r[9]),
        }
        for r in rows
    ]
    return {"runs": runs, "total": len(runs)}


@router.get("/{run_id}")
async def get_run(run_id: str) -> Dict[str, Any]:
    """Get full status and report for a run."""
    run = await _fetch_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return run


@router.post("/{run_id}/retry")
async def retry_run(
    run_id: str,
    background_tasks: BackgroundTasks,
    request: Request,
) -> RunResponse:
    """Re-trigger a failed or completed run with the same parameters."""
    run = await _fetch_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    if run["status"] == "running":
        raise HTTPException(status_code=409, detail="Run is already in progress.")

    paper_id = run["paper_id"]
    pdf_path = await _resolve_pdf_path(paper_id, None)
    if not pdf_path:
        raise HTTPException(
            status_code=422,
            detail="Cannot retry: original PDF no longer available.",
        )

    metadata = {}
    if run.get("paper_title"):
        metadata["title"] = run["paper_title"]

    new_run_id = str(uuid.uuid4())[:12]
    background_tasks.add_task(
        _run_pipeline, new_run_id, paper_id, pdf_path, metadata, request
    )
    return RunResponse(run_id=new_run_id, status="queued",
                       message=f"Retry queued as run {new_run_id}.")


@router.delete("/{run_id}")
async def delete_run(run_id: str) -> Dict[str, str]:
    """Delete a run record from the database."""
    await _ensure_table()
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            sa_text("DELETE FROM reproducibility_runs WHERE run_id = :rid"),
            {"rid": run_id},
        )
        await session.commit()
        deleted = result.rowcount or 0
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return {"deleted": run_id}
