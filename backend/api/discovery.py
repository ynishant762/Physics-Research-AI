"""Discovery API — world model CRUD + hypothesis generation + frontier exploration."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from world_model.model_store import get_store
from world_model.enricher import get_enricher
from world_model.schema import PhysicsHypothesis
from discovery.hypothesis_generator import get_generator
from discovery.frontier_detector import get_detector
from discovery.discovery_engine import get_engine

router = APIRouter()


# ── Request models ─────────────────────────────────────────────────────────────

class EnrichRequest(BaseModel):
    abstract: str = Field(..., min_length=20, max_length=3000)
    title: str = ""
    arxiv_id: str = ""

class HypothesisRequest(BaseModel):
    concept_a: str = Field(..., min_length=1, max_length=200)
    concept_b: str = Field(..., min_length=1, max_length=200)
    context: str = Field("", max_length=1000)
    save: bool = True

class FrontierHypothesisRequest(BaseModel):
    area: str = Field(..., min_length=1, max_length=200,
                      description="Frontier area name from /frontiers")
    context: str = ""

class ConnectRequest(BaseModel):
    concept_a: str = Field(..., min_length=1, max_length=200)
    concept_b: str = Field(..., min_length=1, max_length=200)
    context: str = ""

class BridgeRequest(BaseModel):
    domain_a: str = Field(..., min_length=1, max_length=100)
    domain_b: str = Field(..., min_length=1, max_length=100)

class ExploreRequest(BaseModel):
    domain: Optional[str] = Field(None, max_length=100)
    context: str = ""
    n_hypotheses: int = Field(3, ge=1, le=6)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _vs(request: Request):
    return getattr(getattr(request, "app", None).state, "vector_store", None)


# ── World model endpoints ──────────────────────────────────────────────────────

@router.get("/model")
async def get_model_summary():
    """Return a high-level summary of the Physics World Model."""
    return await get_store().get_summary()


@router.get("/model/concepts")
async def list_concepts(
    domain: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
):
    """List physics concepts, optionally filtered by domain."""
    return {"concepts": await get_store().get_concepts(domain=domain, limit=limit)}


@router.get("/model/concepts/search")
async def search_concepts(
    q: str = Query(..., min_length=1),
    limit: int = Query(10, ge=1, le=50),
):
    """Full-text search over concept names and descriptions."""
    return {"concepts": await get_store().search_concepts(q, limit=limit)}


@router.get("/model/laws")
async def list_laws(domain: Optional[str] = Query(None)):
    """List physics laws, optionally filtered by domain."""
    return {"laws": await get_store().get_laws(domain=domain)}


@router.get("/model/relations")
async def list_relations(
    concept: Optional[str] = Query(None, description="Filter by concept name"),
    relation_type: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
):
    """List world model relations, optionally filtered by concept or type."""
    return {
        "relations": await get_store().get_relations(
            concept=concept, relation_type=relation_type, limit=limit
        )
    }


@router.post("/model/enrich")
async def enrich_from_paper(body: EnrichRequest):
    """
    Extract new concepts and relations from a paper abstract and add them to the world model.
    Returns a summary of what was added.
    """
    try:
        return await get_enricher().enrich_from_paper(
            abstract=body.abstract,
            title=body.title,
            arxiv_id=body.arxiv_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Enrichment failed: {exc}")


# ── Hypothesis endpoints ───────────────────────────────────────────────────────

@router.get("/hypotheses")
async def list_hypotheses(
    status: Optional[str] = Query(None, description="Filter: generated|validated|refuted"),
    limit: int = Query(20, ge=1, le=100),
):
    """Return stored hypotheses, newest first."""
    return {"hypotheses": await get_store().get_hypotheses(status=status, limit=limit)}


@router.post("/hypotheses/generate")
async def generate_hypothesis(body: HypothesisRequest):
    """
    Generate a novel, testable hypothesis connecting two physics concepts.
    Uses the world model's known relations as context, then extends them.
    """
    try:
        return await get_generator().generate(
            concept_a=body.concept_a,
            concept_b=body.concept_b,
            context=body.context,
            save=body.save,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Hypothesis generation failed: {exc}")


@router.post("/hypotheses/from-frontier")
async def generate_frontier_hypothesis(body: FrontierHypothesisRequest, request: Request):
    """
    Generate a hypothesis targeting a known research frontier.
    Optionally searches the vector store for recent papers on the topic.
    """
    vs = _vs(request)
    frontier = next(
        (f for f in get_detector().get_seeded_frontiers() if f["area"] == body.area),
        {"area": body.area, "description": body.context, "domains": []},
    )
    recent_papers: List[Dict] = []
    if vs:
        try:
            recent_papers = await vs.search(body.area, n_results=5)
        except Exception:
            pass
    try:
        return await get_generator().generate_from_frontier(
            frontier=frontier,
            recent_papers=recent_papers,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Frontier hypothesis failed: {exc}")


# ── Frontier & bridge endpoints ────────────────────────────────────────────────

@router.get("/frontiers")
async def list_frontiers(request: Request):
    """
    Detect and list research frontiers from the world model's contradictions,
    domain coverage gaps, and seeded open questions.
    LLM-synthesized — slow (~15s). Cache the result on the frontend.
    """
    vs = _vs(request)
    try:
        return await get_detector().detect(vector_store=vs)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Frontier detection failed: {exc}")


@router.get("/frontiers/seeded")
async def seeded_frontiers():
    """Return the pre-seeded list of known open questions — instant, no LLM."""
    return {"frontiers": get_detector().get_seeded_frontiers()}


@router.post("/bridge")
async def find_cross_domain_bridge(body: BridgeRequest):
    """
    Find deep mathematical or conceptual bridges between two physics domains.
    """
    try:
        return await get_detector().find_cross_domain_bridge(
            domain_a=body.domain_a,
            domain_b=body.domain_b,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Bridge search failed: {exc}")


# ── Connection & exploration endpoints ────────────────────────────────────────

@router.post("/connect")
async def connect_concepts(body: ConnectRequest, request: Request):
    """
    Find all known relations between two concepts plus a novel hypothesis connecting them.
    """
    vs = _vs(request)
    try:
        return await get_engine(vector_store=vs).connect(
            concept_a=body.concept_a,
            concept_b=body.concept_b,
            context=body.context,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Connect failed: {exc}")


@router.post("/explore")
async def explore(body: ExploreRequest, request: Request):
    """
    Full discovery exploration — detects frontiers, generates hypotheses, finds bridges,
    and returns a synthesized strategic overview.

    This is the flagship endpoint. It is slow (60–120s). Call on demand.
    """
    vs = _vs(request)
    try:
        return await get_engine(vector_store=vs).explore(
            domain=body.domain,
            context=body.context,
            n_hypotheses=body.n_hypotheses,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Exploration failed: {exc}")
