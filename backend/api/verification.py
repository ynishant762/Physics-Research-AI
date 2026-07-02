"""Verification API — scientific claim verification endpoints."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from verification.verifier import get_engine

router = APIRouter()


# ── Request models ─────────────────────────────────────────────────────────────

class ClaimRequest(BaseModel):
    claim: str = Field(..., min_length=5, max_length=1000)
    context: str = Field("", max_length=2000)
    n_evidence: int = Field(5, ge=1, le=15)

class PaperRequest(BaseModel):
    text: str = Field(..., min_length=50, max_length=8000)
    title: str = ""
    max_claims: int = Field(10, ge=1, le=20)
    n_evidence: int = Field(3, ge=1, le=10)

class EquationsRequest(BaseModel):
    equations: List[str] = Field(..., min_length=1)
    context: str = Field("", max_length=1000)

class ConsistencyRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=5000)


# ── Dependency ─────────────────────────────────────────────────────────────────

def _engine(request: Request):
    vs = getattr(getattr(request, "app", None), "state", None)
    vs = getattr(vs, "vector_store", None)
    return get_engine(vector_store=vs)


# ── Endpoints ──────────────────────────────────────────────────────────────────

@router.post("/claim")
async def verify_claim(body: ClaimRequest, request: Request):
    """
    Verify a single scientific claim.

    Returns:
    - **verdict**: supported | contested | contradicted | inconsistent
    - **evidence_score**: 0–1 (higher = more supporting evidence)
    - **consistency**: constant checks, physical bound violations, OOM warnings
    - **evidence**: supporting and contradicting papers from the local index
    """
    try:
        return await _engine(request).verify_claim(
            claim=body.claim,
            context=body.context,
            n_evidence=body.n_evidence,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Verification error: {exc}")


@router.post("/paper")
async def verify_paper(body: PaperRequest, request: Request):
    """
    Extract all falsifiable claims from paper text, verify each one,
    and return a structured verification report with an overall summary.
    """
    try:
        return await _engine(request).verify_paper(
            text=body.text,
            title=body.title,
            max_claims=body.max_claims,
            n_evidence=body.n_evidence,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Paper verification error: {exc}")


@router.post("/equations")
async def verify_equations(body: EquationsRequest, request: Request):
    """
    Check a list of LaTeX equations for physics constant accuracy,
    order-of-magnitude plausibility, and physical bound violations.
    Does not require papers to be indexed.
    """
    if not body.equations:
        raise HTTPException(status_code=422, detail="equations list cannot be empty")
    try:
        return await _engine(request).verify_equations(
            equations=body.equations,
            context=body.context,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Equation verification error: {exc}")


@router.post("/consistency")
async def check_consistency(body: ConsistencyRequest, request: Request):
    """
    Run only the deterministic consistency checks (constants, physical bounds,
    order-of-magnitude) on raw text — no LLM call, no vector search.
    Fast and free to call frequently.
    """
    import asyncio
    from verification.consistency_checker import get_checker
    try:
        checker = get_checker()
        result = await asyncio.to_thread(checker.run_all, body.text)
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Consistency check error: {exc}")
