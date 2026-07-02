"""Provenance System API (Phase 18)."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from provenance.tracker import get_provenance_tracker

router = APIRouter()


class TrackRequest(BaseModel):
    statement: str = Field(..., min_length=1)
    source_paper_id: Optional[str] = None
    source_paper_title: Optional[str] = None
    source_paragraph: Optional[str] = None
    source_page: Optional[int] = None
    source_equation: Optional[str] = None
    reasoning_chain: List[str] = Field(default_factory=list)
    agent_name: str = ""
    request_id: Optional[str] = None
    confidence: float = Field(1.0, ge=0.0, le=1.0)
    retrieval_score: float = Field(0.0, ge=0.0, le=1.0)
    verification_score: float = Field(0.0, ge=0.0, le=1.0)
    tags: List[str] = Field(default_factory=list)


class AnnotateRequest(BaseModel):
    text: str = Field(..., min_length=1)
    provenance_map: Dict[str, str] = Field(default_factory=dict)


@router.post("/track")
async def track_statement(body: TrackRequest) -> Dict[str, Any]:
    sid = await get_provenance_tracker().track(
        statement=body.statement,
        source_paper_id=body.source_paper_id,
        source_paper_title=body.source_paper_title,
        source_paragraph=body.source_paragraph,
        source_page=body.source_page,
        source_equation=body.source_equation,
        reasoning_chain=body.reasoning_chain,
        agent_name=body.agent_name,
        request_id=body.request_id,
        confidence=body.confidence,
        retrieval_score=body.retrieval_score,
        verification_score=body.verification_score,
        tags=body.tags,
    )
    return {"statement_id": sid, "tracked": True}


@router.get("/search")
async def search_provenance(
    text: Optional[str] = Query(None),
    agent: Optional[str] = Query(None),
    min_confidence: float = Query(0.0, ge=0.0, le=1.0),
    limit: int = Query(50, ge=1, le=200),
) -> Dict[str, Any]:
    tracker = get_provenance_tracker()
    results = await tracker._store.search(text=text, agent=agent, min_confidence=min_confidence, limit=limit)
    return {"results": [r.to_dict() for r in results], "total": len(results)}


@router.get("/request/{request_id}")
async def get_request_provenance(request_id: str) -> Dict[str, Any]:
    provs = await get_provenance_tracker().get_request_provenance(request_id)
    return {
        "request_id": request_id,
        "statements": [p.to_dict() for p in provs],
        "count": len(provs),
    }


@router.get("/{statement_id}")
async def inspect_provenance(statement_id: str) -> Dict[str, Any]:
    prov = await get_provenance_tracker().inspect(statement_id)
    if prov is None:
        raise HTTPException(status_code=404, detail=f"Statement {statement_id!r} not found")
    return prov.to_dict()


@router.post("/annotate")
async def annotate_text(body: AnnotateRequest) -> Dict[str, Any]:
    annotated = await get_provenance_tracker().annotate_text(body.text, body.provenance_map)
    return {"annotated_text": annotated}
