"""Teaching benchmark — explanation quality scored by definition + example + application presence."""

from typing import List

from evaluation.benchmarks.base import BenchmarkBase, BenchmarkCase, CaseResult

# Proxies for the three teaching components
_DEFINITION_WORDS = ["is defined as", "is the", "refers to", "means", "describes", "known as"]
_EXAMPLE_WORDS = ["for example", "for instance", "such as", "consider", "imagine", "analogy", "like a"]
_APPLICATION_WORDS = ["used in", "applied to", "application", "real-world", "practical", "equation", "formula"]


def _component_score(text: str) -> float:
    lower = text.lower()
    has_def = any(w in lower for w in _DEFINITION_WORDS)
    has_ex  = any(w in lower for w in _EXAMPLE_WORDS)
    has_app = any(w in lower for w in _APPLICATION_WORDS)
    return (has_def + has_ex + has_app) / 3.0


def _kw_score(text: str, keywords: List[str]) -> float:
    lower = text.lower()
    if not keywords:
        return 1.0
    hits = sum(1 for kw in keywords if kw.lower() in lower)
    return hits / len(keywords)


class TeachingBenchmark(BenchmarkBase):
    name = "Teaching"
    description = "Concept explanation quality: definition, example, and application presence + keyword coverage."
    category = "teaching"

    _CASES = [
        BenchmarkCase(
            id="teach_001",
            prompt="Explain the concept of momentum to a high-school student. Include a definition, a real-world example, and the formula.",
            expected=["momentum", "mass", "velocity", "p = mv", "conserved", "collision"],
            metadata={"concept": "momentum"},
        ),
        BenchmarkCase(
            id="teach_002",
            prompt="Explain entropy to a high-school student. Include a definition, an analogy, and how it relates to the arrow of time.",
            expected=["entropy", "disorder", "second law", "thermodynamics", "irreversible", "increases"],
            metadata={"concept": "entropy"},
        ),
        BenchmarkCase(
            id="teach_003",
            prompt="Explain the electric field to a high-school student. Include what it is, how it is visualized (field lines), and its formula.",
            expected=["electric field", "charge", "force", "field lines", "e = f/q", "direction"],
            metadata={"concept": "electric_field"},
        ),
        BenchmarkCase(
            id="teach_004",
            prompt="Explain gravitational potential energy to a high-school student. Include a definition, an example, and the formula.",
            expected=["potential energy", "gravitational", "height", "mgh", "work", "stored"],
            metadata={"concept": "gravitational_potential"},
        ),
        BenchmarkCase(
            id="teach_005",
            prompt="Explain wave interference to a high-school student. Describe both constructive and destructive interference with examples.",
            expected=["interference", "constructive", "destructive", "superposition", "amplitude", "wave"],
            metadata={"concept": "wave_interference"},
        ),
        BenchmarkCase(
            id="teach_006",
            prompt="Explain the photoelectric effect to a high-school student. Include what happens, why classical physics failed to explain it, and Einstein's solution.",
            expected=["photoelectric", "photon", "electron", "frequency", "threshold", "einstein", "quantum"],
            metadata={"concept": "photoelectric_effect"},
        ),
        BenchmarkCase(
            id="teach_007",
            prompt="Explain time dilation in special relativity to a high-school student. Include the concept, a thought experiment, and the formula.",
            expected=["time dilation", "velocity", "light", "slower", "gamma", "lorentz", "twin paradox"],
            metadata={"concept": "time_dilation"},
        ),
        BenchmarkCase(
            id="teach_008",
            prompt="Explain magnetic flux to a high-school student. Include what it measures, how it relates to Faraday's law, and give an example.",
            expected=["magnetic flux", "field", "area", "faraday", "induction", "phi", "emf"],
            metadata={"concept": "magnetic_flux"},
        ),
    ]

    def get_cases(self) -> List[BenchmarkCase]:
        return list(self._CASES)

    def score_response(self, case: BenchmarkCase, response: str) -> CaseResult:
        kw = _kw_score(response, case.expected)
        comp = _component_score(response)
        score = kw * 0.55 + comp * 0.45
        return CaseResult(
            case_id=case.id,
            score=min(score, 1.0),
            raw_output=response,
            expected=case.expected,
            details={
                "keyword_score": round(kw, 3),
                "component_score": round(comp, 3),
            },
        )

    def system_prompt(self) -> str:
        return (
            "You are an enthusiastic physics teacher explaining concepts to a high-school student. "
            "Always provide: (1) a clear definition, (2) a real-world example or analogy, "
            "(3) the relevant formula or application."
        )
