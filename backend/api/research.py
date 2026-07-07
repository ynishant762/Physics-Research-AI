"""Research API — trigger research tasks and Q&A."""
from fastapi import APIRouter, Depends, Request, Query
from pydantic import BaseModel, Field
from typing import Optional, List
from db.database import get_db
from sqlalchemy.ext.asyncio import AsyncSession

router = APIRouter()


class SearchRequest(BaseModel):
    query: str
    project_id: Optional[str] = None
    max_results: int = 20
    deep: bool = False  # True → LLM cross-encoder reranker (slower, higher precision)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=2000,
                          description="Physics question to answer")
    project_id: Optional[str] = None


@router.post("/search")
async def search_papers(req: SearchRequest, request: Request, db: AsyncSession = Depends(get_db)):
    """Direct paper search (non-WS).

    Set deep=True to activate the LLM cross-encoder reranker for high-precision
    results. Only recommended when max_results <= 10; adds ~2-5 s latency.
    """
    from agents.search import SearchAgent

    vs = request.app.state.vector_store
    gs = request.app.state.graph_store

    reranker = None
    if req.deep and req.max_results <= 10:
        from retrieval.reranker import LLMCrossReranker
        reranker = LLMCrossReranker(max_candidates=req.max_results * 2)

    agent = SearchAgent(vs, gs, reranker=reranker)
    papers = await agent.search(req.query, project_id=req.project_id, max_results=req.max_results)
    return {"papers": papers, "count": len(papers)}


@router.post("/ask")
async def ask_physics(req: AskRequest, request: Request):
    """
    Intelligent physics Q&A endpoint.

    Routes the question through the full pipeline:
      1. Intent detection (factual / equation / computation / hypothesis / ...)
      2. GraphRAG retrieval (vector + 2-hop Neo4j expansion + OKF fusion)
      3. Structured context assembly (equations, contradictions, world model, papers)
      4. Answer generation (speculative RAG / multi-hop / single-pass)
      5. Answer verification (cross-check claims against knowledge base)

    Returns a rich response envelope with answer, confidence, flags, and citations.
    Low-confidence responses are logged to the active learning queue automatically.
    """
    import asyncio
    from agents.physics_qa_agent import get_physics_qa_agent

    vs = request.app.state.vector_store
    gs = request.app.state.graph_store
    agent = get_physics_qa_agent(vector_store=vs, graph_store=gs)

    response = await agent.ask(req.question, project_id=req.project_id)

    # Fire-and-forget: log quality signal to active learner
    async def _log():
        try:
            from agents.active_learner import get_active_learner
            await get_active_learner().log_response(req.question, response)
        except Exception:
            pass
    asyncio.ensure_future(_log())

    return response


@router.get("/graph/stats")
async def graph_stats(request: Request):
    stats = await request.app.state.graph_store.get_graph_stats()
    return stats


@router.get("/tasks")
async def list_tasks(
    project_id: Optional[str] = None,
    limit: int = 20,
    db: AsyncSession = Depends(get_db),
):
    from db.database import ResearchTask
    from sqlalchemy import select
    import uuid
    q = select(ResearchTask).order_by(ResearchTask.created_at.desc()).limit(limit)
    if project_id:
        q = q.where(ResearchTask.project_id == uuid.UUID(project_id))
    result = await db.execute(q)
    tasks = result.scalars().all()
    return [
        {
            "id": str(t.id),
            "query": t.query,
            "status": t.status,
            "project_id": str(t.project_id) if t.project_id else None,
            "created_at": t.created_at.isoformat() if t.created_at else None,
        }
        for t in tasks
    ]


@router.get("/active-learning")
async def active_learning_queue(limit: int = Query(50, ge=1, le=200)):
    """Return the active learning queue — topics the agent is prioritising."""
    try:
        from agents.active_learner import get_active_learner
        items = await get_active_learner().get_queue(limit=limit)
        return {"queue": items, "count": len(items)}
    except Exception as e:
        return {"queue": [], "count": 0, "error": str(e)}


@router.get("/temporal/{topic}")
async def temporal_evolution(topic: str, limit: int = Query(20, ge=1, le=100)):
    """Return the temporal knowledge evolution for a tracked physics topic."""
    try:
        from world_model.temporal_tracker import get_temporal_tracker
        tracker = get_temporal_tracker()
        evolution = await tracker.get_evolution(topic, limit=limit)
        summary = await tracker.get_timeline_summary(topic)
        active = await tracker.get_active_topics()
        return {
            "topic": topic,
            "evolution": evolution,
            "summary": summary,
            "active_topics": active,
        }
    except Exception as e:
        return {"topic": topic, "evolution": [], "summary": "", "error": str(e)}


@router.get("/equations")
async def browse_equations(
    domain: Optional[str] = None,
    equation_type: Optional[str] = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    """Browse the equations knowledge base with optional domain/type filters."""
    from db.database import AsyncSessionLocal, Equation
    from sqlalchemy import select
    try:
        async with AsyncSessionLocal() as session:
            q = select(Equation).order_by(Equation.created_at.desc()).offset(offset).limit(limit)
            if domain:
                q = q.where(Equation.physical_domain == domain)
            if equation_type:
                q = q.where(Equation.equation_type == equation_type)
            result = await session.execute(q)
            equations = result.scalars().all()
        return {
            "equations": [
                {
                    "id": str(e.id),
                    "paper_id": e.paper_id,
                    "latex": e.latex,
                    "domain": e.physical_domain,
                    "equation_type": e.equation_type,
                    "complexity": e.complexity_score,
                    "variables": e.variables or {},
                    "context": (e.context or "")[:200],
                }
                for e in equations
            ],
            "count": len(equations),
            "offset": offset,
        }
    except Exception as e:
        return {"equations": [], "count": 0, "error": str(e)}


@router.get("/status")
async def agent_status(request: Request):
    """Return active agent statuses."""
    try:
        ingester = getattr(request.app.state, "ingester", None)
        curator = getattr(request.app.state, "curator", None)
        return {
            "ingester": await ingester.get_status() if ingester else {"running": False},
            "curator": await curator.get_status() if curator else {"running": False},
        }
    except Exception as e:
        return {"error": str(e)}
