"""AnalogyDetector — find and persist cross-domain mathematical analogies.

Sources of analogies:
  1. Pre-seeded known physics analogies (high confidence, no LLM needed)
  2. LLM-detected analogies from equation structural similarity
  3. Graph-based: concepts that share the same mathematical structure

Each analogy is stored as an ANALOGOUS_TO edge in Neo4j and logged in
WorldModelStore as a PhysicsRelation of type 'analogy'.

Seeded analogies cover the richest known cross-domain mappings:
  - Electrical ↔ Mechanical ↔ Thermal systems (impedance analogies)
  - Diffusion ↔ Heat transfer ↔ Viscosity (transport phenomena)
  - Quantum mechanics ↔ Classical optics (wave-particle duality analogies)
  - Statistical mechanics ↔ Information theory (entropy analogies)
  - Renormalization group ↔ Scale-free networks
"""

import asyncio
import json
from typing import Dict, List, Optional, Tuple

from loguru import logger

from utils.llm import ollama_chat


# ── Pre-seeded high-confidence analogies ──────────────────────────────────────

SEED_ANALOGIES: List[Dict] = [
    # Electrical ↔ Mechanical
    {"concept_a": "Electrical Resistance", "concept_b": "Mechanical Damping",
     "domain_a": "electrodynamics", "domain_b": "classical_mechanics",
     "description": "Both oppose flow/motion proportionally (Ohm's law ↔ viscous damping). "
                    "R ↔ b, V ↔ F, I ↔ velocity.", "strength": 0.92},
    {"concept_a": "Capacitance", "concept_b": "Compliance (Spring)",
     "domain_a": "electrodynamics", "domain_b": "classical_mechanics",
     "description": "Energy storage in electric field ↔ elastic potential energy. "
                    "Q = CV ↔ x = F/k.", "strength": 0.90},
    {"concept_a": "Inductance", "concept_b": "Mass (Inertia)",
     "domain_a": "electrodynamics", "domain_b": "classical_mechanics",
     "description": "Both resist changes in their 'flow'. V = L dI/dt ↔ F = m dv/dt.",
     "strength": 0.92},

    # Thermal ↔ Electrical
    {"concept_a": "Thermal Resistance", "concept_b": "Electrical Resistance",
     "domain_a": "thermodynamics", "domain_b": "electrodynamics",
     "description": "Q/t = ΔT/R_thermal ↔ I = V/R_electrical. Fourier's law ↔ Ohm's law.",
     "strength": 0.95},
    {"concept_a": "Heat Capacity", "concept_b": "Capacitance",
     "domain_a": "thermodynamics", "domain_b": "electrodynamics",
     "description": "Q = CΔT (thermal) ↔ Q = CV (electrical). Both store energy.",
     "strength": 0.88},

    # Transport phenomena
    {"concept_a": "Diffusion", "concept_b": "Heat Conduction",
     "domain_a": "statistical_mechanics", "domain_b": "thermodynamics",
     "description": "Fick's law ↔ Fourier's law. Both described by ∂u/∂t = D∇²u.",
     "strength": 0.97},
    {"concept_a": "Diffusion", "concept_b": "Viscous Flow",
     "domain_a": "statistical_mechanics", "domain_b": "fluid_dynamics",
     "description": "Both are transport phenomena with diffusivity/kinematic viscosity "
                    "playing the same role. Navier-Stokes momentum diffusion ↔ Fick's law.",
     "strength": 0.85},

    # Quantum ↔ Classical waves
    {"concept_a": "Schrödinger Equation", "concept_b": "Helmholtz Equation",
     "domain_a": "quantum_mechanics", "domain_b": "electrodynamics",
     "description": "Both are second-order linear PDEs describing wave propagation. "
                    "ψ amplitude ↔ field amplitude. Leads to wave-particle duality insights.",
     "strength": 0.88},
    {"concept_a": "Quantum Tunneling", "concept_b": "Evanescent Wave",
     "domain_a": "quantum_mechanics", "domain_b": "electrodynamics",
     "description": "Particle through classically forbidden barrier ↔ EM wave in "
                    "total internal reflection. Exponentially decaying amplitude in both.",
     "strength": 0.87},
    {"concept_a": "Zero-Point Energy", "concept_b": "Vacuum Fluctuations",
     "domain_a": "quantum_mechanics", "domain_b": "quantum_mechanics",
     "description": "Heisenberg uncertainty → irreducible ground state energy ↔ "
                    "quantum field vacuum fluctuations. Same origin, different context.",
     "strength": 0.90},

    # Statistical mechanics ↔ Information theory
    {"concept_a": "Boltzmann Entropy", "concept_b": "Shannon Entropy",
     "domain_a": "statistical_mechanics", "domain_b": "information_theory",
     "description": "S = -k Σ pᵢ ln pᵢ ↔ H = -Σ pᵢ log pᵢ. Maximum entropy principle "
                    "connects thermodynamics and information theory (Jaynes).",
     "strength": 0.95},
    {"concept_a": "Free Energy", "concept_b": "Kullback-Leibler Divergence",
     "domain_a": "statistical_mechanics", "domain_b": "information_theory",
     "description": "Helmholtz free energy minimization ↔ KL divergence minimization. "
                    "Variational inference in Bayesian ML mirrors thermodynamic equilibrium.",
     "strength": 0.82},

    # Renormalization ↔ Networks
    {"concept_a": "Renormalization Group", "concept_b": "Scale-free Networks",
     "domain_a": "particle_physics", "domain_b": "complex_systems",
     "description": "RG flow under coarse-graining ↔ network structure preservation "
                    "under node aggregation. Both exhibit power-law behavior and fixed points.",
     "strength": 0.78},

    # GR ↔ Classical mechanics
    {"concept_a": "Geodesic Equation", "concept_b": "Newton's Second Law",
     "domain_a": "general_relativity", "domain_b": "classical_mechanics",
     "description": "Free fall in curved spacetime ↔ F = ma in flat space. "
                    "Equivalence principle makes gravity a geometric effect.",
     "strength": 0.85},

    # Fluid ↔ Electrodynamics
    {"concept_a": "Irrotational Flow", "concept_b": "Electrostatics",
     "domain_a": "fluid_dynamics", "domain_b": "electrodynamics",
     "description": "Velocity potential in incompressible irrotational flow satisfies ∇²φ = 0, "
                    "same as electrostatic potential. Stream functions ↔ field lines.",
     "strength": 0.88},
    {"concept_a": "Vorticity", "concept_b": "Magnetic Field",
     "domain_a": "fluid_dynamics", "domain_b": "electrodynamics",
     "description": "Helmholtz vortex theorems ↔ Maxwell equations for B. "
                    "Both are divergence-free (∇·B = 0, ∇·ω = 0).",
     "strength": 0.80},

    # Condensed matter ↔ Particle physics
    {"concept_a": "Phonon", "concept_b": "Photon",
     "domain_a": "condensed_matter", "domain_b": "electrodynamics",
     "description": "Quantised lattice vibrations ↔ quantised EM field excitations. "
                    "Both are bosons, both described by harmonic oscillator quantisation.",
     "strength": 0.85},
    {"concept_a": "Higgs Mechanism", "concept_b": "Superconductivity",
     "domain_a": "particle_physics", "domain_b": "condensed_matter",
     "description": "Anderson-Higgs mechanism: spontaneous symmetry breaking giving "
                    "gauge bosons mass ↔ Meissner effect in superconductors (photon becomes "
                    "massive inside SC). BCS ↔ electroweak symmetry breaking.",
     "strength": 0.90},
]


_ANALOGY_DETECT_SYSTEM = """You are a physics analogy expert.
Given two physics concepts, determine if there is a deep mathematical or structural analogy between them.
An analogy exists when the same mathematical structure (equations, operators, symmetries) describes both.

Return ONLY valid JSON:
{
  "is_analogy": true|false,
  "strength": 0.0-1.0,
  "description": "one sentence explaining the mathematical connection",
  "shared_structure": "name of shared mathematical structure (e.g. diffusion equation, harmonic oscillator)"
}

strength: 0 = coincidental similarity, 0.5 = partial analogy, 0.9+ = deep isomorphism."""


class AnalogyDetector:
    """
    Detects and seeds cross-domain analogies.

    Call `seed_known_analogies()` on startup to populate Neo4j + WorldModel
    with the pre-seeded high-confidence analogies.

    Call `detect_from_equations(equations_a, equations_b)` to check if two
    papers share analogous mathematical structures.
    """

    def __init__(self, graph_store=None, world_model=None):
        self.gs = graph_store
        self.wm = world_model

    async def seed_known_analogies(self) -> int:
        """Persist all SEED_ANALOGIES to Neo4j and WorldModelStore. Idempotent."""
        count = 0
        sem = asyncio.Semaphore(5)

        async def _seed_one(analogy: Dict):
            nonlocal count
            async with sem:
                await self._persist_analogy(analogy)
                count += 1

        await asyncio.gather(*[_seed_one(a) for a in SEED_ANALOGIES], return_exceptions=True)
        logger.info(f"[analogy] Seeded {count} known analogies")
        return count

    async def detect_pair(
        self, concept_a: str, concept_b: str, context: str = ""
    ) -> Optional[Dict]:
        """
        Use LLM to check if concept_a and concept_b are analogous.
        Returns analogy dict or None.
        """
        try:
            prompt = (
                f"Concept A: {concept_a}\n"
                f"Concept B: {concept_b}\n"
                + (f"Context: {context}" if context else "")
            )
            resp = await ollama_chat(
                prompt=prompt,
                system=_ANALOGY_DETECT_SYSTEM,
                temperature=0.1,
                task_type="analysis",
            )
            clean = resp.strip().strip("```json").strip("```").strip()
            result = json.loads(clean)
            if result.get("is_analogy") and result.get("strength", 0) >= 0.5:
                analogy = {
                    "concept_a": concept_a,
                    "concept_b": concept_b,
                    "description": result.get("description", ""),
                    "strength": result.get("strength", 0.5),
                }
                await self._persist_analogy(analogy)
                return analogy
        except Exception as e:
            logger.debug(f"[analogy] detect_pair failed: {e}")
        return None

    async def get_analogies_for(self, concept: str) -> List[Dict]:
        """Return all analogies involving `concept` (from Neo4j or seed list)."""
        # First check Neo4j
        if self.gs:
            try:
                return await self.gs.get_analogies(concept=concept, limit=10)
            except Exception:
                pass
        # Fall back to in-memory seed list
        concept_lower = concept.lower()
        return [
            a for a in SEED_ANALOGIES
            if concept_lower in a["concept_a"].lower()
            or concept_lower in a["concept_b"].lower()
        ][:10]

    async def _persist_analogy(self, analogy: Dict) -> None:
        """Persist one analogy to Neo4j and WorldModelStore."""
        if self.gs:
            try:
                await self.gs.add_analogy(
                    concept_a=analogy["concept_a"],
                    concept_b=analogy["concept_b"],
                    description=analogy.get("description", ""),
                    strength=analogy.get("strength", 0.7),
                    domain_a=analogy.get("domain_a", ""),
                    domain_b=analogy.get("domain_b", ""),
                )
            except Exception as e:
                logger.debug(f"[analogy] Neo4j persist failed: {e}")

        if self.wm:
            try:
                from world_model.schema import PhysicsRelation
                await self.wm.add_relation(PhysicsRelation(
                    from_concept=analogy["concept_a"],
                    to_concept=analogy["concept_b"],
                    relation_type="analogy",
                    description=analogy.get("description", ""),
                    strength=analogy.get("strength", 0.7),
                    source="analogy_detector",
                ))
            except Exception as e:
                logger.debug(f"[analogy] WM persist failed: {e}")


# ── Module-level singleton ─────────────────────────────────────────────────────

_detector: Optional[AnalogyDetector] = None


def get_analogy_detector(graph_store=None, world_model=None) -> AnalogyDetector:
    global _detector
    if _detector is None:
        _detector = AnalogyDetector(graph_store=graph_store, world_model=world_model)
    else:
        if graph_store and _detector.gs is None:
            _detector.gs = graph_store
        if world_model and _detector.wm is None:
            _detector.wm = world_model
    return _detector
