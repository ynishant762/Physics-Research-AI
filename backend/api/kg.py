"""FastAPI router for the Physics Knowledge Graph API.

Mount in main.py with:
    from api.kg import router as kg_router
    app.include_router(kg_router, prefix="/api/kg")

Endpoints:
  GET    /api/kg/graph           — fetch graph (filterable by domain/cluster)
  POST   /api/kg/build           — build a graph fragment from raw text
  GET    /api/kg/search          — ILIKE search across nodes
  GET    /api/kg/nodes/{node_id} — single node with its edges
  DELETE /api/kg/nodes/{node_id} — delete a node (and referencing edges)
  GET    /api/kg/stats           — aggregate statistics
"""

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from db.kg_store import (
    _ensure_tables,
    get_graph,
    search_nodes,
    get_node,
    delete_node,
    get_stats,
)
from agents.knowledge_graph_builder import get_kg_builder

router = APIRouter()

# ── Lazy init flag (avoids repeated DDL checks after startup) ─────────────────

_INIT_DONE = False


async def _lazy_init() -> None:
    global _INIT_DONE
    if not _INIT_DONE:
        await _ensure_tables()
        _INIT_DONE = True


# ── Request models ────────────────────────────────────────────────────────────

class BuildRequest(BaseModel):
    text: str
    source_ref: str = "unknown"
    domain: str = ""


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("/graph")
async def get_graph_endpoint(
    domain: str = Query(default="", description="Filter nodes by domain"),
    cluster: str = Query(default="", description="Filter nodes by cluster_hint"),
    limit: int = Query(default=400, ge=1, le=2000, description="Max nodes to return"),
) -> Dict[str, Any]:
    """
    Return nodes and edges for the knowledge graph.

    When domain or cluster are provided only matching nodes are returned,
    and only edges where both endpoints are in the returned node set.
    """
    await _lazy_init()

    graph = await get_graph(
        domain=domain or None,
        cluster=cluster or None,
        limit=limit,
    )
    return {
        "nodes": graph["nodes"],
        "edges": graph["edges"],
        "meta": {
            "node_count": len(graph["nodes"]),
            "edge_count": len(graph["edges"]),
        },
    }


@router.post("/build")
async def build_graph(req: BuildRequest) -> Dict[str, Any]:
    """
    Build a knowledge graph fragment from raw physics text and persist it.

    The LLM decomposes the text into typed nodes and edges according to the
    KG Architect system prompt, validates the closed vocabulary, then upserts
    all nodes and edges into the database.
    """
    await _lazy_init()

    graph = await get_kg_builder().build(
        text=req.text,
        source_ref=req.source_ref,
        domain=req.domain,
    )
    return {
        **graph,
        "nodes_added": len(graph.get("nodes", [])),
        "edges_added": len(graph.get("edges", [])),
    }


@router.get("/search")
async def search_nodes_endpoint(
    q: str = Query(..., min_length=1, description="Search query"),
) -> Dict[str, Any]:
    """
    Search nodes by label, summary, or tags using case-insensitive ILIKE matching.
    """
    await _lazy_init()

    nodes = await search_nodes(q)
    return {"nodes": nodes}


@router.get("/nodes/{node_id}")
async def get_node_endpoint(node_id: str) -> Dict[str, Any]:
    """
    Return a single node including all edges where it appears as source or target.
    """
    await _lazy_init()

    node = await get_node(node_id)
    if node is None:
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found.")
    return node


@router.delete("/nodes/{node_id}")
async def delete_node_endpoint(node_id: str) -> Dict[str, str]:
    """
    Delete a node and all edges that reference it.
    """
    await _lazy_init()

    deleted = await delete_node(node_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found.")
    return {"deleted": node_id}


@router.get("/stats")
async def get_stats_endpoint() -> Dict[str, Any]:
    """
    Return aggregate statistics: node count, edge count, distinct domains, relation types.
    """
    await _lazy_init()

    return await get_stats()


@router.post("/seed")
async def seed_graph() -> Dict[str, Any]:
    """
    Insert a curated set of canonical physics nodes and edges directly (no LLM).
    Idempotent — uses INSERT ON CONFLICT DO UPDATE so safe to call multiple times.
    """
    await _lazy_init()

    from db.kg_store import upsert_node, upsert_edge

    nodes = [
        # ── Axioms ────────────────────────────────────────────────────────────
        {"id": "newtons-first-law",    "type": "Axiom",    "label": "Newton's First Law",    "summary": "A body remains at rest or in uniform motion unless acted on by a net external force.", "domain": "classical_mechanics", "equations": [], "tags": ["mechanics","inertia"], "confidence": 1.0, "source_refs": ["Principia Mathematica 1687"], "cluster_hint": "classical_mechanics"},
        {"id": "newtons-second-law",   "type": "Axiom",    "label": "Newton's Second Law",   "summary": "The net force on a body equals its mass times acceleration.", "domain": "classical_mechanics", "equations": ["F = ma"], "tags": ["mechanics","force"], "confidence": 1.0, "source_refs": ["Principia Mathematica 1687"], "cluster_hint": "classical_mechanics"},
        {"id": "newtons-third-law",    "type": "Axiom",    "label": "Newton's Third Law",    "summary": "For every action there is an equal and opposite reaction.", "domain": "classical_mechanics", "equations": [], "tags": ["mechanics","reaction"], "confidence": 1.0, "source_refs": ["Principia Mathematica 1687"], "cluster_hint": "classical_mechanics"},
        # ── Theories ──────────────────────────────────────────────────────────
        {"id": "classical-mechanics",  "type": "Theory",   "label": "Classical Mechanics",   "summary": "Newtonian framework describing motion of macroscopic bodies under forces; valid at speeds much less than light and lengths much greater than atoms.", "domain": "classical_mechanics", "equations": ["F = ma", "E_k = \\frac{1}{2}mv^2"], "tags": ["mechanics","newton"], "confidence": 1.0, "source_refs": ["Principia Mathematica 1687"], "cluster_hint": "classical_mechanics"},
        {"id": "quantum-mechanics",    "type": "Theory",   "label": "Quantum Mechanics",     "summary": "Framework governing physics at atomic and subatomic scales via wavefunctions and probabilistic measurement outcomes.", "domain": "quantum_physics", "equations": ["\\hat{H}\\psi = E\\psi"], "tags": ["quantum","wavefunction"], "confidence": 1.0, "source_refs": ["Dirac 1930"], "cluster_hint": "quantum_physics"},
        {"id": "special-relativity",   "type": "Theory",   "label": "Special Relativity",    "summary": "Einstein's 1905 theory unifying space and time; asserts the speed of light is constant in all inertial frames.", "domain": "relativity", "equations": ["E = mc^2"], "tags": ["relativity","spacetime","einstein"], "confidence": 1.0, "source_refs": ["Einstein 1905"], "cluster_hint": "relativity"},
        {"id": "general-relativity",   "type": "Theory",   "label": "General Relativity",    "summary": "Einstein's 1915 theory of gravitation describing gravity as spacetime curvature caused by mass-energy.", "domain": "relativity", "equations": ["G_{\\mu\\nu} = \\frac{8\\pi G}{c^4} T_{\\mu\\nu}"], "tags": ["gravity","curvature","einstein"], "confidence": 1.0, "source_refs": ["Einstein 1915"], "cluster_hint": "relativity"},
        {"id": "electromagnetism",     "type": "Theory",   "label": "Classical Electrodynamics", "summary": "Maxwell's unified theory of electric and magnetic fields; predicts electromagnetic waves travelling at speed c.", "domain": "electromagnetism", "equations": ["\\nabla \\cdot \\mathbf{E} = \\frac{\\rho}{\\varepsilon_0}"], "tags": ["maxwell","electric","magnetic"], "confidence": 1.0, "source_refs": ["Maxwell 1865"], "cluster_hint": "electromagnetism"},
        # ── Equations ─────────────────────────────────────────────────────────
        {"id": "schrodinger-eq",       "type": "Equation", "label": "Schrödinger Equation",  "summary": "The fundamental equation of non-relativistic quantum mechanics governing wavefunction evolution.", "domain": "quantum_physics", "equations": ["i\\hbar\\frac{\\partial}{\\partial t}\\psi = \\hat{H}\\psi"], "tags": ["wavefunction","quantum"], "confidence": 1.0, "source_refs": ["Schrödinger 1926"], "cluster_hint": "quantum_physics"},
        {"id": "einstein-field-eq",    "type": "Equation", "label": "Einstein Field Equations","summary": "Ten coupled nonlinear PDEs relating spacetime curvature (Einstein tensor G) to energy-momentum (T).", "domain": "relativity", "equations": ["G_{\\mu\\nu} + \\Lambda g_{\\mu\\nu} = \\frac{8\\pi G}{c^4} T_{\\mu\\nu}"], "tags": ["gravity","GR"], "confidence": 1.0, "source_refs": ["Einstein 1915"], "cluster_hint": "relativity"},
        {"id": "maxwell-equations",    "type": "Equation", "label": "Maxwell's Equations",   "summary": "Four equations governing electromagnetic fields in terms of sources (charges and currents).", "domain": "electromagnetism", "equations": ["\\nabla \\times \\mathbf{B} = \\mu_0\\mathbf{J} + \\mu_0\\varepsilon_0\\frac{\\partial \\mathbf{E}}{\\partial t}"], "tags": ["maxwell","EM"], "confidence": 1.0, "source_refs": ["Maxwell 1865"], "cluster_hint": "electromagnetism"},
        {"id": "dirac-equation",       "type": "Equation", "label": "Dirac Equation",        "summary": "Relativistic wave equation for spin-1/2 particles; naturally predicts antiparticles.", "domain": "quantum_physics", "equations": ["(i\\gamma^\\mu\\partial_\\mu - m)\\psi = 0"], "tags": ["relativistic","spinor","dirac"], "confidence": 1.0, "source_refs": ["Dirac 1928"], "cluster_hint": "quantum_physics"},
        # ── Constants ─────────────────────────────────────────────────────────
        {"id": "speed-of-light",       "type": "Constant", "label": "Speed of Light c",      "summary": "Fundamental constant c = 299792458 m/s; the maximum speed of information propagation in vacuum.", "domain": "fundamental", "equations": ["c = 299{,}792{,}458 \\text{ m/s}"], "tags": ["c","light"], "confidence": 1.0, "source_refs": ["CODATA 2018"], "cluster_hint": "constants"},
        {"id": "planck-constant",      "type": "Constant", "label": "Planck Constant h",     "summary": "Sets the scale of quantum action; h = 6.626×10⁻³⁴ J·s.", "domain": "quantum_physics", "equations": ["h = 6.626 \\times 10^{-34} \\text{ J·s}"], "tags": ["planck","quantum"], "confidence": 1.0, "source_refs": ["CODATA 2018"], "cluster_hint": "constants"},
        {"id": "gravitational-const",  "type": "Constant", "label": "Gravitational Constant G","summary": "Newton's gravitational constant G = 6.674×10⁻¹¹ N·m²/kg².", "domain": "classical_mechanics", "equations": ["G = 6.674 \\times 10^{-11} \\text{ N·m}^2/\\text{kg}^2"], "tags": ["gravity","newton"], "confidence": 1.0, "source_refs": ["CODATA 2018"], "cluster_hint": "constants"},
        # ── Concepts ──────────────────────────────────────────────────────────
        {"id": "conservation-energy",  "type": "Concept",  "label": "Conservation of Energy","summary": "Total energy of an isolated system remains constant; energy converts between forms but is never created or destroyed.", "domain": "thermodynamics", "equations": ["\\Delta E = 0"], "tags": ["energy","conservation"], "confidence": 1.0, "source_refs": ["Helmholtz 1847"], "cluster_hint": "thermodynamics"},
        {"id": "wave-particle-duality","type": "Concept",  "label": "Wave–Particle Duality", "summary": "Quantum objects exhibit both wave-like interference and particle-like detection depending on the measurement context.", "domain": "quantum_physics", "equations": ["\\lambda = h/p"], "tags": ["deBroglie","quantum"], "confidence": 1.0, "source_refs": ["de Broglie 1924"], "cluster_hint": "quantum_physics"},
        {"id": "superposition",        "type": "Concept",  "label": "Quantum Superposition", "summary": "A quantum system can exist in a linear combination of multiple distinct states simultaneously until measured.", "domain": "quantum_physics", "equations": ["\\psi = \\alpha|0\\rangle + \\beta|1\\rangle"], "tags": ["superposition","quantum"], "confidence": 1.0, "source_refs": ["Dirac 1930"], "cluster_hint": "quantum_physics"},
        # ── Phenomena ─────────────────────────────────────────────────────────
        {"id": "photoelectric-effect", "type": "Phenomenon","label": "Photoelectric Effect", "summary": "Light above a threshold frequency ejects electrons from metals; demonstrated quantization of electromagnetic energy.", "domain": "quantum_physics", "equations": ["E = h\\nu - \\phi"], "tags": ["photon","einstein"], "confidence": 1.0, "source_refs": ["Einstein 1905"], "cluster_hint": "quantum_physics"},
        {"id": "black-body-radiation", "type": "Phenomenon","label": "Blackbody Radiation",  "summary": "Thermal radiation spectrum of an ideal absorber; explained by Planck by quantizing oscillator energies.", "domain": "thermodynamics", "equations": ["B_\\nu = \\frac{2h\\nu^3}{c^2}\\frac{1}{e^{h\\nu/k_BT}-1}"], "tags": ["planck","thermal"], "confidence": 1.0, "source_refs": ["Planck 1900"], "cluster_hint": "thermodynamics"},
        {"id": "gravitational-waves",  "type": "Phenomenon","label": "Gravitational Waves",  "summary": "Ripples in spacetime curvature generated by accelerating masses; first directly detected by LIGO in 2015.", "domain": "relativity", "equations": ["h_{\\mu\\nu} = \\frac{16\\pi G}{c^4}T_{\\mu\\nu}"], "tags": ["LIGO","gravity"], "confidence": 0.98, "source_refs": ["Abbott et al. 2016"], "cluster_hint": "relativity"},
    ]

    edges = [
        {"id": "e-qm-derives-schrodinger",    "source_id": "schrodinger-eq",      "target_id": "quantum-mechanics",   "relation": "derives_from",   "rationale": "The Schrödinger equation is the central postulate from which non-relativistic QM is derived.",   "weight": 1.0},
        {"id": "e-cm-derives-f-ma",           "source_id": "newtons-second-law",  "target_id": "classical-mechanics", "relation": "derives_from",   "rationale": "Newton's second law F=ma is the core axiom of classical mechanics.",                             "weight": 1.0},
        {"id": "e-n1-requires-cm",            "source_id": "newtons-first-law",   "target_id": "classical-mechanics", "relation": "derives_from",   "rationale": "Newton's first law is a special case of the second law (F=0 implies a=0).",                     "weight": 0.9},
        {"id": "e-n3-requires-cm",            "source_id": "newtons-third-law",   "target_id": "classical-mechanics", "relation": "derives_from",   "rationale": "Newton's third law completes the axiomatic foundation of classical mechanics.",                  "weight": 0.9},
        {"id": "e-maxwell-derives-em",        "source_id": "maxwell-equations",   "target_id": "electromagnetism",    "relation": "derives_from",   "rationale": "Maxwell's four equations are the mathematical statement of classical electrodynamics.",            "weight": 1.0},
        {"id": "e-einfield-derives-gr",       "source_id": "einstein-field-eq",   "target_id": "general-relativity",  "relation": "derives_from",   "rationale": "The Einstein field equations are the defining equations of general relativity.",                  "weight": 1.0},
        {"id": "e-sr-generalizes-cm",         "source_id": "special-relativity",  "target_id": "classical-mechanics", "relation": "generalizes",    "rationale": "SR reduces to Newtonian mechanics at v≪c; it is the more general theory.",                     "weight": 0.9},
        {"id": "e-gr-generalizes-sr",         "source_id": "general-relativity",  "target_id": "special-relativity",  "relation": "generalizes",    "rationale": "GR includes curved spacetime and gravity; SR is the flat-spacetime special case.",               "weight": 0.9},
        {"id": "e-dirac-extends-schrodinger", "source_id": "dirac-equation",      "target_id": "schrodinger-eq",      "relation": "extends",        "rationale": "The Dirac equation is the relativistic extension of the Schrödinger equation for spin-1/2 particles.", "weight": 0.95},
        {"id": "e-photoelectric-supports-qm", "source_id": "photoelectric-effect","target_id": "quantum-mechanics",   "relation": "supports",       "rationale": "The photoelectric effect was direct experimental evidence for photon quantization, supporting QM.",  "weight": 0.9},
        {"id": "e-blackbody-supports-qm",     "source_id": "black-body-radiation","target_id": "quantum-mechanics",   "relation": "supports",       "rationale": "Planck's blackbody formula required quantized energy levels, a foundational QM result.",           "weight": 0.9},
        {"id": "e-gwaves-supports-gr",        "source_id": "gravitational-waves", "target_id": "general-relativity",  "relation": "supports",       "rationale": "Direct detection of gravitational waves by LIGO confirmed a key GR prediction.",                  "weight": 0.98},
        {"id": "e-sr-requires-c",             "source_id": "special-relativity",  "target_id": "speed-of-light",      "relation": "requires",       "rationale": "SR is built on the postulate that c is constant in all inertial frames.",                        "weight": 1.0},
        {"id": "e-schrodinger-requires-h",    "source_id": "schrodinger-eq",      "target_id": "planck-constant",     "relation": "requires",       "rationale": "ℏ = h/2π appears explicitly in the Schrödinger equation.",                                     "weight": 1.0},
        {"id": "e-waveparticle-requires-h",   "source_id": "wave-particle-duality","target_id": "planck-constant",    "relation": "requires",       "rationale": "The de Broglie wavelength λ=h/p directly involves Planck's constant.",                          "weight": 0.9},
        {"id": "e-superposition-requires-qm", "source_id": "superposition",       "target_id": "quantum-mechanics",   "relation": "requires",       "rationale": "Superposition is a direct consequence of the linearity of the Schrödinger equation.",            "weight": 1.0},
        {"id": "e-gr-requires-g",             "source_id": "general-relativity",  "target_id": "gravitational-const", "relation": "requires",       "rationale": "G sets the strength of gravity in the Einstein field equations.",                               "weight": 1.0},
        {"id": "e-em-predicts-c",             "source_id": "electromagnetism",    "target_id": "speed-of-light",      "relation": "predicts",       "rationale": "Maxwell's equations predict EM waves travel at c = 1/√(μ₀ε₀).",                              "weight": 1.0},
        {"id": "e-conservation-applies-cm",   "source_id": "conservation-energy", "target_id": "classical-mechanics", "relation": "applies_to",     "rationale": "Energy conservation holds throughout classical mechanics as a consequence of time-translation symmetry.", "weight": 0.9},
        {"id": "e-waveparticle-analogous-sr", "source_id": "wave-particle-duality","target_id": "special-relativity", "relation": "analogous_to",   "rationale": "Both QM wave-particle duality and SR challenge classical intuitions about the nature of particles and fields.", "weight": 0.6},
    ]

    added_nodes = 0
    added_edges = 0
    errors: list[str] = []
    for node in nodes:
        try:
            await upsert_node(node)
            added_nodes += 1
        except Exception as exc:
            errors.append(f"node {node.get('id')}: {exc}")
    for edge in edges:
        try:
            await upsert_edge(edge)
            added_edges += 1
        except Exception as exc:
            errors.append(f"edge {edge.get('id')}: {exc}")

    return {"seeded_nodes": added_nodes, "seeded_edges": added_edges, "errors": errors[:5]}
