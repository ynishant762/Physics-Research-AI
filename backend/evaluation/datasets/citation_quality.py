"""Citation quality benchmark dataset (Phase 16)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from evaluation.datasets.physics_qa import BenchmarkItem


def get_citation_dataset() -> List[BenchmarkItem]:
    """
    Each item: question = text with citations, expected_answer = score range (low/medium/high).
    metadata['papers'] = list of paper dicts for citation_quality_score().
    """
    return [
        BenchmarkItem("cit_001",
            "General relativity predicts gravitational waves [Einstein, 1916] which were detected by LIGO [Abbott et al., 2016]. The merger produced 3 solar masses of energy [Abbott et al., 2016].",
            "high",
            "easy", "citation_quality",
            {"papers": [{"year": 1916}, {"year": 2016}, {"year": 2016}]}, ["citation"]),
        BenchmarkItem("cit_002",
            "Quantum mechanics is a theory. It explains atomic spectra. Electrons have spin. The nucleus contains protons and neutrons. Chemistry depends on quantum effects.",
            "low",
            "easy", "citation_quality",
            {"papers": [{"year": 1925}, {"year": 1926}]}, ["citation"]),
        BenchmarkItem("cit_003",
            "The standard model [Glashow, 1961] [Weinberg, 1967] [Salam, 1968] unifies electromagnetic and weak forces. The Higgs mechanism [Higgs, 1964] gives particles mass. The W and Z bosons were discovered at CERN [UA1, 1983] [UA2, 1983].",
            "high",
            "medium", "citation_quality",
            {"papers": [{"year": 1961}, {"year": 1967}, {"year": 1968}, {"year": 1964}, {"year": 1983}]}, ["citation"]),
        BenchmarkItem("cit_004",
            "Superconductivity was discovered by Onnes in 1911. BCS theory explains it through Cooper pairs. High-temperature superconductors were found in 1986.",
            "medium",
            "medium", "citation_quality",
            {"papers": [{"year": 1911}, {"year": 1957}, {"year": 1986}]}, ["citation"]),
        BenchmarkItem("cit_005",
            "The universe is expanding.",
            "low",
            "easy", "citation_quality",
            {"papers": [{"year": 1929}]}, ["citation"]),
        BenchmarkItem("cit_006",
            "Dark energy accounts for approximately 68% of the total energy content of the universe [Perlmutter, 1999] [Riess, 1998], discovered through observations of Type Ia supernovae [Schmidt, 1998]. The cosmological constant Λ provides the simplest model [Weinberg, 1989].",
            "high",
            "medium", "citation_quality",
            {"papers": [{"year": 1999}, {"year": 1998}, {"year": 1998}, {"year": 1989}]}, ["citation"]),
        BenchmarkItem("cit_007",
            "Quantum computing uses qubits instead of classical bits for computation. It could solve certain problems exponentially faster.",
            "low",
            "medium", "citation_quality",
            {"papers": [{"year": 1985}, {"year": 1994}]}, ["citation"]),
        BenchmarkItem("cit_008",
            "The discovery of the electron [Thomson, 1897], the proton [Rutherford, 1919], and the neutron [Chadwick, 1932] established nuclear structure. Nuclear fission [Hahn, 1939] released enormous energy. The atomic nucleus model [Bohr, 1913] explained hydrogen spectra.",
            "high",
            "medium", "citation_quality",
            {"papers": [{"year": 1897}, {"year": 1919}, {"year": 1932}, {"year": 1939}, {"year": 1913}]}, ["citation"]),
        BenchmarkItem("cit_009",
            "Neutrino oscillations were confirmed by Super-Kamiokande [Fukuda, 1998] and SNO [Ahmad, 2002], demonstrating that neutrinos have mass contrary to the original standard model prediction. The Nobel Prize was awarded to Kajita and McDonald [Nobel, 2015].",
            "high",
            "hard", "citation_quality",
            {"papers": [{"year": 1998}, {"year": 2002}, {"year": 2015}]}, ["citation"]),
        BenchmarkItem("cit_010",
            "Lasers have many applications in physics.",
            "low",
            "easy", "citation_quality",
            {"papers": [{"year": 1960}]}, ["citation"]),
    ]
