"""Retrieval benchmark — relevance ranking scored by Precision@3."""

import re
from typing import List, Set

from evaluation.benchmarks.base import BenchmarkBase, BenchmarkCase, CaseResult


def _extract_selected_ids(response: str, all_ids: List[str]) -> List[str]:
    """Extract passage IDs mentioned in the response (e.g. P1, P2, P3)."""
    upper = response.upper()
    found = []
    for pid in all_ids:
        if pid.upper() in upper:
            found.append(pid)
    return found


def _precision_at_k(selected: List[str], relevant: Set[str], k: int = 3) -> float:
    top_k = selected[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for pid in top_k if pid in relevant)
    return hits / k


class RetrievalBenchmark(BenchmarkBase):
    name = "Retrieval"
    description = "Passage relevance ranking; scored by Precision@3 against ground-truth relevant set."
    category = "retrieval"

    _CASES = [
        BenchmarkCase(
            id="ret_001",
            prompt=(
                "Query: 'quantum entanglement experimental evidence'\n"
                "Select the most relevant passages (list by ID, e.g. P1, P3, P5):\n"
                "P1: Bell inequality violations were experimentally confirmed by Aspect et al. in 1982.\n"
                "P2: Classical mechanics describes motion of macroscopic objects.\n"
                "P3: Entangled photon pairs show correlated polarization measurements.\n"
                "P4: The Pythagorean theorem relates sides of right triangles.\n"
                "P5: GHZ states provide a test of quantum mechanics without inequalities.\n"
                "Which passages are relevant to the query?"
            ),
            expected={"relevant_ids": {"P1", "P3", "P5"}, "all_ids": ["P1", "P2", "P3", "P4", "P5"]},
            metadata={"k": 3},
        ),
        BenchmarkCase(
            id="ret_002",
            prompt=(
                "Query: 'superconductor critical temperature materials'\n"
                "Select relevant passages:\n"
                "P1: YBCO achieves superconductivity above liquid nitrogen temperature (77 K).\n"
                "P2: Photosynthesis uses chlorophyll to capture sunlight.\n"
                "P3: Mercury was the first material found to be superconducting (Tc = 4.2 K).\n"
                "P4: Hydrogen sulfide under pressure shows Tc up to 203 K.\n"
                "P5: The Riemann hypothesis concerns the zeros of the zeta function.\n"
                "Which passages are relevant?"
            ),
            expected={"relevant_ids": {"P1", "P3", "P4"}, "all_ids": ["P1", "P2", "P3", "P4", "P5"]},
            metadata={"k": 3},
        ),
        BenchmarkCase(
            id="ret_003",
            prompt=(
                "Query: 'dark matter detection experiments'\n"
                "Select relevant passages:\n"
                "P1: The LUX-ZEPLIN experiment uses liquid xenon to detect WIMP interactions.\n"
                "P2: Bragg diffraction reveals crystal structure via X-ray scattering.\n"
                "P3: XENON1T set limits on spin-independent WIMP-nucleon cross section.\n"
                "P4: Galaxy rotation curves show mass discrepancy attributed to dark matter.\n"
                "P5: Plate tectonics describes the motion of Earth's lithospheric plates.\n"
                "Which passages are relevant?"
            ),
            expected={"relevant_ids": {"P1", "P3", "P4"}, "all_ids": ["P1", "P2", "P3", "P4", "P5"]},
            metadata={"k": 3},
        ),
        BenchmarkCase(
            id="ret_004",
            prompt=(
                "Query: 'Higgs boson mass measurement CERN'\n"
                "Select relevant passages:\n"
                "P1: The Higgs boson was discovered at CERN in 2012 with a mass of ~125 GeV.\n"
                "P2: CMS and ATLAS collaborations measured Higgs coupling strengths.\n"
                "P3: The Drake equation estimates the number of communicating civilizations.\n"
                "P4: Photon mass is constrained to be less than 10⁻¹⁴ eV/c².\n"
                "P5: Run 2 LHC data refined Higgs boson mass to 125.09 ± 0.24 GeV.\n"
                "Which passages are relevant?"
            ),
            expected={"relevant_ids": {"P1", "P2", "P5"}, "all_ids": ["P1", "P2", "P3", "P4", "P5"]},
            metadata={"k": 3},
        ),
        BenchmarkCase(
            id="ret_005",
            prompt=(
                "Query: 'neutron star equation of state nuclear matter'\n"
                "Select relevant passages:\n"
                "P1: Neutron stars have densities exceeding nuclear saturation density.\n"
                "P2: Quantum chromodynamics governs quark-gluon interactions.\n"
                "P3: GW170817 neutron star merger constrained the tidal deformability.\n"
                "P4: Enzyme kinetics are described by the Michaelis-Menten equation.\n"
                "P5: Nuclear symmetry energy affects the radius-mass relation of neutron stars.\n"
                "Which passages are relevant?"
            ),
            expected={"relevant_ids": {"P1", "P3", "P5"}, "all_ids": ["P1", "P2", "P3", "P4", "P5"]},
            metadata={"k": 3},
        ),
        BenchmarkCase(
            id="ret_006",
            prompt=(
                "Query: 'topological insulators surface states band structure'\n"
                "Select relevant passages:\n"
                "P1: Topological insulators have gapless surface states protected by time-reversal symmetry.\n"
                "P2: Bi₂Se₃ is a prototypical 3D topological insulator with Dirac cone surface states.\n"
                "P3: The Meissner effect expels magnetic flux from a superconductor.\n"
                "P4: Angle-resolved photoemission spectroscopy (ARPES) maps the band structure.\n"
                "P5: The photoelectric effect demonstrated the particle nature of light.\n"
                "Which passages are relevant?"
            ),
            expected={"relevant_ids": {"P1", "P2", "P4"}, "all_ids": ["P1", "P2", "P3", "P4", "P5"]},
            metadata={"k": 3},
        ),
        BenchmarkCase(
            id="ret_007",
            prompt=(
                "Query: 'cosmic microwave background anisotropy inflation'\n"
                "Select relevant passages:\n"
                "P1: Planck satellite measurements reveal CMB temperature anisotropies at 10⁻⁵ level.\n"
                "P2: The Standard Model of particle physics has 17 fundamental particles.\n"
                "P3: Inflationary models predict a scale-invariant spectrum of primordial fluctuations.\n"
                "P4: BICEP2/Keck Array constrain primordial gravitational wave amplitude.\n"
                "P5: The Chandrasekhar limit gives the maximum mass of a white dwarf.\n"
                "Which passages are relevant?"
            ),
            expected={"relevant_ids": {"P1", "P3", "P4"}, "all_ids": ["P1", "P2", "P3", "P4", "P5"]},
            metadata={"k": 3},
        ),
        BenchmarkCase(
            id="ret_008",
            prompt=(
                "Query: 'quantum computing error correction fault tolerance'\n"
                "Select relevant passages:\n"
                "P1: Surface codes achieve fault-tolerant quantum computation with threshold ~1%.\n"
                "P2: The three-qubit bit-flip code corrects single-qubit errors.\n"
                "P3: Schrödinger's cat is a thought experiment about quantum superposition.\n"
                "P4: Topological quantum codes use non-Abelian anyons for decoherence-free qubits.\n"
                "P5: Classical error correction uses redundancy to detect and fix bit flips.\n"
                "Which passages are relevant?"
            ),
            expected={"relevant_ids": {"P1", "P2", "P4"}, "all_ids": ["P1", "P2", "P3", "P4", "P5"]},
            metadata={"k": 3},
        ),
    ]

    def get_cases(self) -> List[BenchmarkCase]:
        return list(self._CASES)

    def score_response(self, case: BenchmarkCase, response: str) -> CaseResult:
        all_ids = case.expected["all_ids"]
        relevant = case.expected["relevant_ids"]
        k = case.metadata.get("k", 3)

        selected = _extract_selected_ids(response, all_ids)
        prec = _precision_at_k(selected, relevant, k)

        return CaseResult(
            case_id=case.id,
            score=prec,
            raw_output=response,
            expected=list(relevant),
            details={
                "selected_ids": selected,
                "relevant_ids": list(relevant),
                f"precision_at_{k}": round(prec, 3),
            },
        )

    def system_prompt(self) -> str:
        return (
            "You are an information retrieval assistant. "
            "Given a query and passages, identify which passages are relevant. "
            "List the relevant passage IDs (P1, P2, etc.) in order of relevance."
        )
