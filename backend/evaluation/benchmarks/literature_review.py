"""Literature review benchmark — structure + keyword coverage scoring."""

import re
from typing import List

from evaluation.benchmarks.base import BenchmarkBase, BenchmarkCase, CaseResult

_STRUCTURE_MARKERS = [
    r"\bintroduc",
    r"\bsummar",
    r"\bfound|finding",
    r"\bconclud|conclusion",
    r"\bstud(y|ies)",
]


def _structure_score(text: str) -> float:
    lower = text.lower()
    hits = sum(1 for pat in _STRUCTURE_MARKERS if re.search(pat, lower))
    return hits / len(_STRUCTURE_MARKERS)


def _kw_score(text: str, keywords: List[str]) -> float:
    lower = text.lower()
    if not keywords:
        return 1.0
    hits = sum(1 for kw in keywords if kw.lower() in lower)
    return hits / len(keywords)


class LiteratureReviewBenchmark(BenchmarkBase):
    name = "Literature Review"
    description = "Mini literature review quality — structure markers + topic keyword coverage."
    category = "literature_review"

    _CASES = [
        BenchmarkCase(
            id="lr_001",
            prompt=(
                "Write a short literature review paragraph on quantum entanglement based on "
                "these findings:\n"
                "- Bell (1964) proved no local hidden-variable theory can explain quantum correlations.\n"
                "- Aspect et al. (1982) experimentally confirmed Bell inequality violations.\n"
                "- Ekert (1991) proposed using entanglement for quantum key distribution.\n"
                "Synthesize these findings in 150–200 words."
            ),
            expected=["entanglement", "bell", "aspect", "quantum", "correlation", "hidden variable", "key distribution"],
            metadata={"topic": "quantum_entanglement"},
        ),
        BenchmarkCase(
            id="lr_002",
            prompt=(
                "Synthesize these dark matter research findings in a short review paragraph:\n"
                "- Rubin & Ford (1970) observed anomalous galaxy rotation curves.\n"
                "- Planck Collaboration (2015) found ~26% of universe is dark matter.\n"
                "- LUX-ZEPLIN (2022) set stringent WIMP cross-section upper limits.\n"
                "Write 150–200 words."
            ),
            expected=["dark matter", "rotation curve", "wimp", "planck", "detection", "galaxy", "universe"],
            metadata={"topic": "dark_matter"},
        ),
        BenchmarkCase(
            id="lr_003",
            prompt=(
                "Write a brief literature review on high-temperature superconductivity based on:\n"
                "- Bednorz & Müller (1986) discovered superconductivity above 35 K in cuprates.\n"
                "- Wu et al. (1987) achieved Tc > 77 K in YBCO.\n"
                "- Drozdov et al. (2015) found 203 K superconductivity in H₂S under pressure.\n"
                "150–200 words."
            ),
            expected=["superconductivity", "critical temperature", "cuprate", "ybco", "pressure", "bcs", "cooper"],
            metadata={"topic": "superconductivity"},
        ),
        BenchmarkCase(
            id="lr_004",
            prompt=(
                "Synthesize these gravitational wave findings:\n"
                "- LIGO (2016) first detected gravitational waves from binary black hole merger.\n"
                "- Abbott et al. (2017) observed neutron star merger GW170817 with EM counterpart.\n"
                "- Hulse & Taylor (1974) provided indirect evidence via pulsar timing.\n"
                "Write a 150–200 word review paragraph."
            ),
            expected=["gravitational wave", "ligo", "binary", "merger", "neutron star", "black hole", "general relativity"],
            metadata={"topic": "gravitational_waves"},
        ),
        BenchmarkCase(
            id="lr_005",
            prompt=(
                "Review recent particle physics findings:\n"
                "- Higgs boson discovery at CERN (2012) confirmed Standard Model.\n"
                "- Muon g-2 experiment (2021) measured anomalous magnetic moment deviating 4.2σ from SM.\n"
                "- LHCb (2022) found hints of lepton universality violation.\n"
                "Write 150–200 words synthesizing these results."
            ),
            expected=["higgs", "standard model", "boson", "muon", "anomalous", "lepton universality", "cern"],
            metadata={"topic": "particle_physics"},
        ),
    ]

    def get_cases(self) -> List[BenchmarkCase]:
        return list(self._CASES)

    def score_response(self, case: BenchmarkCase, response: str) -> CaseResult:
        kw = _kw_score(response, case.expected)
        struct = _structure_score(response)
        score = kw * 0.7 + struct * 0.3
        return CaseResult(
            case_id=case.id,
            score=min(score, 1.0),
            raw_output=response,
            expected=case.expected,
            details={
                "keyword_score": round(kw, 3),
                "structure_score": round(struct, 3),
            },
        )

    def system_prompt(self) -> str:
        return (
            "You are a scientific writer. Write clear, concise literature review paragraphs "
            "that synthesize multiple research findings, identify trends, and cite authors."
        )
