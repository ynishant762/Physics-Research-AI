"""Stage 4 — Simulation Planning.

Classifies the paper's simulation type and maps it to an available backend.

Uses:
  1. Keyword scan of equations + methodology text against SimType taxonomy
  2. LLM tiebreak when keyword evidence is weak
  3. Maps SimType to the best-matching TOOL_REGISTRY function name

If the detected simulation type has no backend implementation, sets
is_supported=False and provides a structured unsupported_reason.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Dict, List, Optional, Tuple

from loguru import logger

from utils.llm import ollama_chat
from agents.reproducibility.schema import (
    ExtractedEquation,
    PaperAnalysis,
    Parameter,
    SimType,
    SimulationPlan,
)

# ---------------------------------------------------------------------------
# Keyword → SimType scoring table
# ---------------------------------------------------------------------------

_SIM_TYPE_KEYWORDS: Dict[SimType, List[str]] = {
    SimType.ODE: [
        "ordinary differential", "ode", "runge-kutta", "rk4",
        "euler method", "ivp", "ddt",
    ],
    SimType.PDE: [
        "partial differential", "pde", "finite difference",
        "heat equation", "wave equation", "laplacian",
        "poisson", "navier", "stokes",
    ],
    SimType.MONTE_CARLO: [
        "monte carlo", "random walk", "stochastic",
        "markov", "sampling", "metropolis",
    ],
    SimType.MOLECULAR_DYNAMICS: [
        "molecular dynamics", "lennard-jones", "force field",
        "trajectory", "md simulation",
    ],
    SimType.FEM: [
        "finite element", "fem", "galerkin", "mesh", "variational",
    ],
    SimType.FDTD: [
        "fdtd", "finite-difference time-domain", "yee",
        "maxwell", "electromagnetic field",
    ],
    SimType.N_BODY: [
        "n-body", "nbody", "gravitational", "planetary",
        "kepler", "orbital",
    ],
    SimType.QUANTUM: [
        "quantum circuit", "qubit", "schrödinger", "schrodinger",
        "hamiltonian", "eigenvalue", "wavefunction",
    ],
    SimType.STATISTICAL: [
        "ising model", "partition function", "statistical mechanics",
        "ensemble", "boltzmann",
    ],
    SimType.OPTIMIZATION: [
        "optimization", "gradient descent", "minimization",
        "objective function", "cost function",
    ],
}

# ---------------------------------------------------------------------------
# SimType → backend function mapping
# ---------------------------------------------------------------------------

_TYPE_TO_BACKEND: Dict[SimType, Optional[str]] = {
    SimType.ODE:                "rk4_method",
    SimType.PDE:                "solve_heat_equation_fd",
    SimType.MONTE_CARLO:        "monte_carlo_integration",
    SimType.MOLECULAR_DYNAMICS: "simulate_md",
    SimType.FEM:                "solve_fem_1d",
    SimType.FDTD:               "simulate_fdtd_2d",
    SimType.N_BODY:             "simulate_nbody",
    SimType.QUANTUM:            "solve_quantum_harmonic_oscillator",
    SimType.STATISTICAL:        "simulate_ising_model",
    SimType.OPTIMIZATION:       None,
    SimType.AGENT_BASED:        None,
    SimType.OTHER:              None,
}

# ---------------------------------------------------------------------------
# LLM system prompt
# ---------------------------------------------------------------------------

_CLASSIFIER_SYSTEM = (
    "You are a physics simulation classifier. "
    "Given methodology text, classify the primary simulation type. "
    "Respond with exactly one of these labels: "
    + ", ".join(st.value for st in SimType)
    + ". Output only the label, nothing else."
)


# ---------------------------------------------------------------------------
# SimulationPlanner
# ---------------------------------------------------------------------------


class SimulationPlanner:
    """Stage 4: classifies simulation type and maps it to a backend function."""

    # ── Public interface ──────────────────────────────────────────────────────

    async def plan(
        self,
        analysis: PaperAnalysis,
        equations: List[ExtractedEquation],
        parameters: List[Parameter],
    ) -> SimulationPlan:
        """Classify simulation type and build a SimulationPlan.

        Returns a fully-populated SimulationPlan.  Never raises.
        """
        try:
            candidate_text = (
                analysis.methodology_text[:2000]
                + " "
                + " ".join(eq.latex for eq in equations[:10])
            ).lower()

            scores, matched_keywords = self._score_all_types(candidate_text)
            best_type, best_score = self._pick_best(scores)

            llm_used = False
            if best_score == 0:
                logger.debug("[planner] keyword score=0 — calling LLM classifier")
                best_type = await self._classify_with_llm(candidate_text[:1500])
                matched_keywords = []
                llm_used = True

            backend_fn = _TYPE_TO_BACKEND.get(best_type)
            is_supported = backend_fn is not None
            unsupported_reason = (
                ""
                if is_supported
                else (
                    f"Simulation type {best_type.value} has no backend implementation. "
                    "Required: custom solver."
                )
            )

            missing_params = [p.name for p in parameters if p.is_missing]
            required_params = [p.name for p in parameters]

            confidence = self._calc_confidence(best_score, llm_used)

            plan = SimulationPlan(
                sim_type=best_type,
                backend_function=backend_fn,
                confidence=confidence,
                is_supported=is_supported,
                unsupported_reason=unsupported_reason,
                required_parameters=required_params,
                missing_parameters=missing_params,
                routing_keywords=matched_keywords,
            )
            logger.debug(
                f"[planner] type={best_type.value} backend={backend_fn} "
                f"confidence={confidence:.2f} missing={len(missing_params)}"
            )
            return plan

        except Exception as exc:
            logger.warning(f"[planner] plan() failed: {exc}")
            return SimulationPlan(
                sim_type=SimType.OTHER,
                backend_function=None,
                confidence=0.0,
                is_supported=False,
                unsupported_reason=f"Planning error: {exc}",
            )

    # ── Keyword scoring ───────────────────────────────────────────────────────

    def _score_all_types(
        self, text: str
    ) -> Tuple[Dict[SimType, int], List[str]]:
        """Return per-type hit counts and a flat list of all matched keywords."""
        scores: Dict[SimType, int] = {}
        all_matched: List[str] = []

        for sim_type, keywords in _SIM_TYPE_KEYWORDS.items():
            hits = 0
            for kw in keywords:
                if kw in text:
                    hits += 1
                    all_matched.append(kw)
            scores[sim_type] = hits

        return scores, all_matched

    def _pick_best(
        self, scores: Dict[SimType, int]
    ) -> Tuple[SimType, int]:
        """Return the SimType with the highest score and that score.

        On a genuine tie at a non-zero score, returns score=0 to signal
        that the LLM tiebreak should be used.
        """
        best_type = SimType.ODE
        best_score = -1
        tied = False

        for sim_type, score in scores.items():
            if score > best_score:
                best_score = score
                best_type = sim_type
                tied = False
            elif score == best_score and best_score > 0:
                tied = True

        if tied:
            logger.debug(
                f"[planner] keyword tie at score={best_score} — delegating to LLM"
            )
            return best_type, 0

        return best_type, max(best_score, 0)

    # ── LLM classifier ────────────────────────────────────────────────────────

    async def _classify_with_llm(self, text: str) -> SimType:
        """Ask the LLM to classify the simulation type.  Defaults to ODE on failure."""
        try:
            response = await ollama_chat(
                prompt=f"Methodology text:\n{text}",
                system=_CLASSIFIER_SYSTEM,
                temperature=0.05,
                task_type="classification",
            )
            raw = response.strip().lower()
            for sim_type in SimType:
                if sim_type.value in raw:
                    logger.debug(f"[planner] LLM classified as {sim_type.value}")
                    return sim_type
            logger.warning(
                f"[planner] LLM returned unrecognised label {raw!r} — defaulting to ODE"
            )
            return SimType.ODE
        except Exception as exc:
            logger.warning(f"[planner] LLM classification failed: {exc}")
            return SimType.ODE

    # ── Confidence calculation ────────────────────────────────────────────────

    @staticmethod
    def _calc_confidence(keyword_score: int, llm_used: bool) -> float:
        """Map keyword hit count to a [0.3, 0.95] confidence value."""
        if llm_used:
            return 0.3
        raw = keyword_score / (keyword_score + 2)
        return min(raw, 0.95)
