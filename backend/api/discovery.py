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
async def generate_hypothesis(body: HypothesisRequest, request: Request):
    """
    Generate a novel, testable hypothesis connecting two physics concepts.
    Uses the world model's known relations as context, then extends them.
    Auto-watches both concepts in the curator so the knowledge base grows
    in the direction the research is heading.
    """
    try:
        result = await get_generator().generate(
            concept_a=body.concept_a,
            concept_b=body.concept_b,
            context=body.context,
            save=body.save,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Hypothesis generation failed: {exc}")

    # Auto-expand knowledge base: watch both concepts so the curator
    # will continuously pull new papers on them.
    curator = getattr(getattr(request, "app", None).state, "curator", None)
    if curator is not None:
        for concept in (body.concept_a, body.concept_b):
            try:
                await curator.watch_topic(
                    topic=concept,
                    project_id="global",
                    interval_hours=12,
                )
            except Exception:
                pass  # Non-critical — never fail hypothesis generation over this

    return result


class HypothesisStatusUpdate(BaseModel):
    status: str  # confirmed | rejected | partial | generated
    notes: str = ""


@router.patch("/hypotheses/{hypothesis_id}/status")
async def update_hypothesis_status(
    hypothesis_id: int,
    body: HypothesisStatusUpdate,
    request: Request,
):
    """
    Update a hypothesis outcome (confirmed/rejected/partial).

    RAG feedback loop: adjusts retrieval scores for papers linked to the
    hypothesis's concepts so future searches surface more (or less) of them.
    """
    # Map outcome → feedback signal for ChromaDB paper scores
    feedback_map = {
        "confirmed":  0.8,
        "partial":    0.3,
        "rejected":  -0.6,
        "generated":  0.0,
        "validated":  0.8,
        "refuted":   -0.6,
    }

    try:
        updated = await get_store().update_hypothesis_status(
            hypothesis_id=hypothesis_id,
            status=body.status,
            notes=body.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Hypothesis {hypothesis_id} not found")

    # Apply feedback signal to related papers in ChromaDB
    signal = feedback_map.get(body.status, 0.0)
    if signal != 0.0:
        vs = _vs(request)
        if vs:
            concepts = updated.get("concepts") or []
            try:
                n_updated = await vs.update_papers_feedback(concepts, signal)
                updated["feedback_papers_updated"] = n_updated
            except Exception as e:
                updated["feedback_error"] = str(e)

    return updated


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


@router.get("/analogies")
async def list_analogies(
    concept: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    request: Request = None,
):
    """List cross-domain analogies stored in Neo4j (ANALOGOUS_TO edges)."""
    gs = getattr(getattr(request, "app", None).state, "graph_store", None) if request else None
    if not gs:
        return {"analogies": [], "count": 0, "error": "graph store not available"}
    try:
        analogies = await gs.get_analogies(concept=concept or "", limit=limit)
        return {"analogies": analogies, "count": len(analogies)}
    except Exception as e:
        return {"analogies": [], "count": 0, "error": str(e)}


@router.get("/contradictions")
async def list_contradictions(
    topic: Optional[str] = Query(None),
    resolved: Optional[bool] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    request: Request = None,
):
    """List detected contradictions from the knowledge base."""
    from db.database import AsyncSessionLocal, Contradiction
    from sqlalchemy import select
    try:
        async with AsyncSessionLocal() as session:
            q = select(Contradiction).order_by(Contradiction.severity.desc()).limit(limit)
            if topic:
                q = q.where(Contradiction.topic.ilike(f"%{topic}%"))
            if resolved is not None:
                q = q.where(Contradiction.resolved == resolved)
            result = await session.execute(q)
            rows = result.scalars().all()
        return {
            "contradictions": [
                {
                    "id": str(r.id),
                    "paper_a_id": r.paper_a_id,
                    "paper_b_id": r.paper_b_id,
                    "claim_a": (r.claim_a_text or "")[:300],
                    "claim_b": (r.claim_b_text or "")[:300],
                    "topic": r.topic,
                    "severity": r.severity,
                    "resolved": r.resolved,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
                for r in rows
            ],
            "count": len(rows),
        }
    except Exception as e:
        return {"contradictions": [], "count": 0, "error": str(e)}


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
