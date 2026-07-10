"""
PhysicsResearch AI -- FastAPI Backend
"""

from dotenv import load_dotenv
load_dotenv(dotenv_path="./../.env")

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
import asyncio
import json
from loguru import logger

from db.database import init_db
from memory.vector_store import VectorStore
from memory.graph_store import GraphStore
from agents.director import ResearchDirector
from api.projects import router as projects_router
from api.papers import router as papers_router
from api.research import router as research_router
from api.upload import router as upload_router
from api.agents import router as agents_router
from api.system import router as system_router
from api.curator import router as curator_router
from api.math_api import router as math_router
from api.simulation import router as simulation_router
from api.teaching import router as teaching_router
from api.verification import router as verification_router
from api.improvement import router as improvement_router
from api.observability import router as observability_router
from api.discovery import router as discovery_router
from api.registry import router as registry_router
from api.protocol import router as protocol_router
from api.artifacts import router as artifacts_router
from api.workflows import router as workflows_router
from api.experiment import router as experiment_router
from api.evaluation import router as evaluation_router
from api.provenance import router as provenance_router
from api.ontology import router as ontology_router
from api.notebook import router as notebook_router
from api.plugins import router as plugins_router
from api.feedback import router as feedback_router
from api.reporting import router as reporting_router
from api.dashboard import router as dashboard_router
from api.physics import router as physics_router
from api.ingester import router as ingester_router
from api.reproducibility import router as reproducibility_router
from api.kg import router as kg_router
from api.orchestrate import router as orchestrate_router
from api.websocket import ConnectionManager
from monitoring.middleware import RequestTimingMiddleware
from monitoring.telemetry import get_metrics
from monitoring.request_context import loguru_patcher
from monitoring.log_buffer import loguru_sink
from cache.manager import get_cache
from utils.model_router import get_router
from services.curator import BackgroundCurator
from services.knowledge_ingester import KnowledgeIngester


manager = ConnectionManager()

# Structured logging — inject request_id into every record + feed ring buffer
logger.configure(patcher=loguru_patcher)
logger.add(loguru_sink, level="DEBUG", format="{message}")


async def _cleanup_old_memories():
    """Delete memory rows older than 30 days to prevent unbounded growth."""
    try:
        from sqlalchemy import text as sa_text
        from db.database import AsyncSessionLocal
        async with AsyncSessionLocal() as session:
            r1 = await session.execute(
                sa_text("DELETE FROM agent_memories WHERE created_at < NOW() - INTERVAL '30 days'")
            )
            r2 = await session.execute(
                sa_text("DELETE FROM episodic_memories WHERE created_at < NOW() - INTERVAL '30 days'")
            )
            await session.commit()
            deleted = (r1.rowcount or 0) + (r2.rowcount or 0)
            if deleted:
                logger.info(f"[memory] Pruned {deleted} stale memory rows (>30 days)")
    except Exception as e:
        logger.warning(f"[memory] Cleanup skipped (table may not exist yet): {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("PhysicsResearch AI starting up...")
    await init_db()
    app.state.vector_store = VectorStore()
    await app.state.vector_store.initialize()
    app.state.graph_store = GraphStore()
    await app.state.graph_store.initialize()
    app.state.ws_manager = manager
    # Warm up the cache manager singleton
    get_cache()
    # Discover available Ollama models and assign to routing tiers
    await get_router().initialize()
    # Build capability-based model registry (enriches the tier router)
    from registry.model_registry import get_registry as _get_model_registry
    await _get_model_registry().initialize()
    # Prune long-term memory rows older than 30 days
    await _cleanup_old_memories()
    # Ensure performance_logs table exists
    from improvement.performance_tracker import _ensure_table as _ensure_perf_table
    await _ensure_perf_table()
    # Ensure Phase 16-27 tables exist
    from experiment.tracker import ExperimentTracker
    await ExperimentTracker()._ensure_table()
    from notebook.notebook import ResearchNotebook
    await ResearchNotebook()._ensure_table()
    from feedback.collector import FeedbackCollector
    await FeedbackCollector()._ensure_table()
    from provenance.tracker import ProvenanceStore
    await ProvenanceStore()._ensure_table()
    # Ensure ARE reproducibility_runs table exists
    from agents.reproducibility.engine import _ensure_table as _ensure_are_table
    await _ensure_are_table()
    # Initialise Physics World Model (creates tables + idempotent seed)
    from world_model.model_store import get_store as _get_wm_store
    await _get_wm_store().initialize()
    # Start background paper-discovery curator
    curator = BackgroundCurator(
        vector_store=app.state.vector_store,
        graph_store=app.state.graph_store,
        ws_manager=manager,
    )
    app.state.curator = curator
    await curator.start()
    # Start multi-phase continuous knowledge ingester (papers + web + graph + world model)
    ingester = KnowledgeIngester(
        vector_store=app.state.vector_store,
        graph_store=app.state.graph_store,
        ws_manager=manager,
    )
    app.state.ingester = ingester
    await ingester.start()
    # Seed cross-domain analogies into Neo4j + WorldModelStore (idempotent, fast)
    try:
        from agents.analogy_detector import get_analogy_detector
        from world_model.model_store import get_store as _wm_store
        analogy_detector = get_analogy_detector(
            graph_store=app.state.graph_store,
            world_model=_wm_store(),
        )
        asyncio.ensure_future(analogy_detector.seed_known_analogies())
    except Exception as e:
        logger.warning(f"Analogy seeding skipped: {e}")
    logger.info("All services initialized")
    yield
    logger.info("Shutting down...")
    await curator.stop()
    await ingester.stop()


app = FastAPI(
    title="PhysicsResearch AI",
    description="Autonomous Research Scientist Agent for Physics Students",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:4000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:4000",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RequestTimingMiddleware)

# Routers
app.include_router(projects_router, prefix="/api/projects", tags=["Projects"])
app.include_router(papers_router, prefix="/api/papers", tags=["Papers"])
app.include_router(research_router, prefix="/api/research", tags=["Research"])
app.include_router(upload_router, prefix="/api/upload", tags=["Upload"])
app.include_router(agents_router, prefix="/api/agents", tags=["Agents"])
app.include_router(curator_router, prefix="/api/curator", tags=["Curator"])
app.include_router(math_router, prefix="/api/math", tags=["Math"])
app.include_router(simulation_router, prefix="/api/simulation", tags=["Simulation"])
app.include_router(teaching_router, prefix="/api/teaching", tags=["Teaching"])
app.include_router(verification_router, prefix="/api/verification", tags=["Verification"])
app.include_router(improvement_router, prefix="/api/improvement", tags=["Improvement"])
app.include_router(observability_router, prefix="/api/observability", tags=["Observability"])
app.include_router(discovery_router,    prefix="/api/discovery",    tags=["Discovery"])
app.include_router(registry_router,     prefix="/api/registry",     tags=["Registry"])
app.include_router(protocol_router,    prefix="/api/protocol",    tags=["Protocol"])
app.include_router(artifacts_router,   prefix="/api/artifacts",   tags=["Artifacts"])
app.include_router(workflows_router,   prefix="/api/workflows",   tags=["Workflows"])
app.include_router(experiment_router,  prefix="/api/experiment",  tags=["Experiment"])
app.include_router(evaluation_router,  prefix="/api/evaluation",  tags=["Evaluation"])
app.include_router(provenance_router,  prefix="/api/provenance",  tags=["Provenance"])
app.include_router(ontology_router,    prefix="/api/ontology",    tags=["Ontology"])
app.include_router(notebook_router,    prefix="/api/notebook",    tags=["Notebook"])
app.include_router(plugins_router,     prefix="/api/plugins",     tags=["Plugins"])
app.include_router(feedback_router,    prefix="/api/feedback",    tags=["Feedback"])
app.include_router(reporting_router,   prefix="/api/reporting",   tags=["Reporting"])
app.include_router(dashboard_router,   prefix="/api/dashboard",   tags=["Dashboard"])
app.include_router(physics_router,   prefix="/api",   tags=["physics"])
app.include_router(ingester_router,         prefix="/api/ingester",         tags=["Ingester"])
app.include_router(reproducibility_router,  prefix="/api/reproducibility",  tags=["Reproducibility"])
app.include_router(kg_router,               prefix="/api/kg",               tags=["KnowledgeGraph"])
app.include_router(orchestrate_router,      prefix="/api/orchestrate",      tags=["Orchestrator"])
app.include_router(system_router, prefix="/api", tags=["System"])


@app.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    await manager.connect(websocket, client_id)
    try:
        while True:
            data = await websocket.receive_text()
            msg = json.loads(data)
            director = ResearchDirector(
                vector_store=websocket.app.state.vector_store,
                graph_store=websocket.app.state.graph_store,
                ws_manager=manager,
                client_id=client_id,
            )
            asyncio.create_task(director.handle(msg))
    except WebSocketDisconnect:
        manager.disconnect(client_id)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(client_id)


@app.get("/health")
async def health():
    return {"status": "ok", "service": "PhysicsResearch AI"}


@app.get("/metrics")
async def metrics():
    """Expose in-process performance metrics (alias for /api/observability/metrics)."""
    from monitoring.slo import evaluate_slos
    registry = get_metrics()
    cache = get_cache()
    return {
        "metrics": registry.snapshot(),
        "cache": cache.stats(),
        "slo": evaluate_slos(),
    }
