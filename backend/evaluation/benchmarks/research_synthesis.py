"""Research synthesis benchmark — theme identification + comparison language scoring."""

import re
from typing import List

from evaluation.benchmarks.base import BenchmarkBase, BenchmarkCase, CaseResult

_COMPARISON_WORDS = [
    "however", "while", "whereas", "contrast", "both", "similarly",
    "although", "despite", "conversely", "on the other hand",
]


def _kw_score(text: str, keywords: List[str]) -> float:
    lower = text.lower()
    if not keywords:
        return 1.0
    hits = sum(1 for kw in keywords if kw.lower() in lower)
    return hits / len(keywords)


def _comparison_score(text: str) -> float:
    lower = text.lower()
    hits = sum(1 for w in _COMPARISON_WORDS if w in lower)
    return min(hits / 3, 1.0)  # need at least 3 comparison words for full marks


class ResearchSynthesisBenchmark(BenchmarkBase):
    name = "Research Synthesis"
    description = "Identify common themes and contradictions across findings; scored by keyword + comparison language."
    category = "research_synthesis"

    _CASES = [
        BenchmarkCase(
            id="rs_001",
            prompt=(
                "Synthesize these findings and identify common themes and contradictions:\n"
                "Finding A: Quantum tunneling rates increase exponentially with decreasing barrier width.\n"
                "Finding B: At temperatures below 1 K, tunneling dominates over thermal activation.\n"
                "Finding C: Some enzymes use quantum tunneling for proton transfer, but classical models also explain rates.\n"
                "What do these findings have in common? What do they contradict?"
            ),
            expected=["tunneling", "barrier", "temperature", "quantum", "thermal", "proton", "common"],
            metadata={"domain": "quantum_tunneling"},
        ),
        BenchmarkCase(
            id="rs_002",
            prompt=(
                "Identify common themes and contradictions:\n"
                "Study 1: Black holes emit Hawking radiation, causing slow evaporation.\n"
                "Study 2: The information paradox suggests information may be lost in black holes.\n"
                "Study 3: Recent holographic principle work proposes information is preserved on the event horizon.\n"
            ),
            expected=["hawking", "information", "event horizon", "entropy", "holographic", "contradiction", "paradox"],
            metadata={"domain": "black_holes"},
        ),
        BenchmarkCase(
            id="rs_003",
            prompt=(
                "Synthesize these cosmology results:\n"
                "Result 1: CMB measurements give H₀ = 67.4 km/s/Mpc (Planck 2018).\n"
                "Result 2: Cepheid calibration gives H₀ = 73.0 km/s/Mpc (Riess 2019).\n"
                "Result 3: Strong lensing gives H₀ = 73.3 km/s/Mpc (H0LiCOW).\n"
                "What tension exists? What are the common findings?"
            ),
            expected=["hubble constant", "tension", "planck", "cepheid", "discrepancy", "cosmological", "measurement"],
            metadata={"domain": "cosmology"},
        ),
        BenchmarkCase(
            id="rs_004",
            prompt=(
                "Compare and synthesize:\n"
                "Paper A: Superconducting qubits achieve 99.9% single-qubit gate fidelity.\n"
                "Paper B: Trapped ion qubits achieve 99.9% fidelity with longer coherence times.\n"
                "Paper C: Photonic qubits suffer from photon loss but scale more easily.\n"
            ),
            expected=["fidelity", "coherence", "qubit", "superconducting", "trapped ion", "photonic", "trade-off"],
            metadata={"domain": "quantum_computing"},
        ),
        BenchmarkCase(
            id="rs_005",
            prompt=(
                "Synthesize these plasma physics findings:\n"
                "Observation 1: Tokamak fusion reactors require plasma temperatures > 100 million K.\n"
                "Observation 2: Inertial confinement fusion (NIF, 2022) achieved ignition milestone.\n"
                "Observation 3: Both approaches face engineering challenges in materials and energy balance.\n"
            ),
            expected=["plasma", "fusion", "tokamak", "inertial", "confinement", "ignition", "energy"],
            metadata={"domain": "plasma_physics"},
        ),
        BenchmarkCase(
            id="rs_006",
            prompt=(
                "Compare these neutrino physics results:\n"
                "Experiment A: Solar neutrino flux deficit explained by flavor oscillation.\n"
                "Experiment B: Atmospheric neutrinos show oscillation with different mixing angles.\n"
                "Experiment C: Sterile neutrino anomalies remain unconfirmed across multiple experiments.\n"
            ),
            expected=["neutrino", "oscillation", "flavor", "mixing", "sterile", "solar", "atmospheric"],
            metadata={"domain": "neutrino_physics"},
        ),
        BenchmarkCase(
            id="rs_007",
            prompt=(
                "Synthesize the following:\n"
                "Study A: Deep inelastic scattering revealed quarks inside protons.\n"
                "Study B: QCD predicts quark confinement — free quarks cannot be observed.\n"
                "Study C: Lattice QCD simulations confirm hadron masses from first principles.\n"
            ),
            expected=["quark", "confinement", "qcd", "proton", "hadron", "lattice", "scattering"],
            metadata={"domain": "particle_physics"},
        ),
        BenchmarkCase(
            id="rs_008",
            prompt=(
                "Identify themes and contradictions:\n"
                "Finding 1: General relativity predicts space-time curvature from mass-energy.\n"
                "Finding 2: Quantum field theory is incompatible with general relativity at Planck scale.\n"
                "Finding 3: String theory and loop quantum gravity both attempt unification but remain unverified.\n"
            ),
            expected=["general relativity", "quantum", "unification", "planck", "string theory", "loop", "incompatible"],
            metadata={"domain": "quantum_gravity"},
        ),
    ]

    def get_cases(self) -> List[BenchmarkCase]:
        return list(self._CASES)

    def score_response(self, case: BenchmarkCase, response: str) -> CaseResult:
        kw = _kw_score(response, case.expected)
        comp = _comparison_score(response)
        score = kw * 0.65 + comp * 0.35
        return CaseResult(
            case_id=case.id,
            score=min(score, 1.0),
            raw_output=response,
            expected=case.expected,
            details={
                "keyword_score": round(kw, 3),
                "comparison_language_score": round(comp, 3),
            },
        )

    def system_prompt(self) -> str:
        return (
            "You are a scientific researcher. Identify common themes, contradictions, "
            "and research gaps when synthesizing multiple scientific findings."
        )
