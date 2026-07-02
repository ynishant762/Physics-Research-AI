"""Physics QA benchmark — factual questions scored by keyword coverage."""

from typing import List

from evaluation.benchmarks.base import BenchmarkBase, BenchmarkCase, CaseResult


def _kw_score(response: str, keywords: List[str]) -> float:
    text = response.lower()
    if not keywords:
        return 1.0
    hits = sum(1 for kw in keywords if kw.lower() in text)
    return hits / len(keywords)


class PhysicsQABenchmark(BenchmarkBase):
    name = "Physics QA"
    description = "Factual physics questions scored by required keyword presence."
    category = "physics_qa"

    _CASES = [
        BenchmarkCase(
            id="pqa_001",
            prompt="What is Newton's Second Law of Motion? State it precisely.",
            expected=["force", "mass", "acceleration", "f", "ma"],
            metadata={"topic": "classical_mechanics", "difficulty": "easy"},
        ),
        BenchmarkCase(
            id="pqa_002",
            prompt="State the First Law of Thermodynamics and write its mathematical form.",
            expected=["energy", "heat", "work", "conservation", "delta u", "internal"],
            metadata={"topic": "thermodynamics", "difficulty": "easy"},
        ),
        BenchmarkCase(
            id="pqa_003",
            prompt=(
                "Describe the Heisenberg Uncertainty Principle. "
                "Include the mathematical expression."
            ),
            expected=["position", "momentum", "uncertainty", "planck", "h-bar", "delta x", "delta p"],
            metadata={"topic": "quantum_mechanics", "difficulty": "medium"},
        ),
        BenchmarkCase(
            id="pqa_004",
            prompt="What is the Schrödinger equation (time-dependent form)? What does each term represent?",
            expected=["psi", "hamiltonian", "wave function", "energy", "time", "partial"],
            metadata={"topic": "quantum_mechanics", "difficulty": "medium"},
        ),
        BenchmarkCase(
            id="pqa_005",
            prompt="What is the value of the speed of light in a vacuum and why is it significant?",
            expected=["3", "10^8", "299", "constant", "relativity", "vacuum"],
            metadata={"topic": "special_relativity", "difficulty": "easy"},
        ),
        BenchmarkCase(
            id="pqa_006",
            prompt="State Maxwell's equations in differential form. What physical law does each represent?",
            expected=["gauss", "faraday", "ampere", "divergence", "curl", "electric", "magnetic"],
            metadata={"topic": "electromagnetism", "difficulty": "hard"},
        ),
        BenchmarkCase(
            id="pqa_007",
            prompt="Explain the photoelectric effect and its significance for quantum theory.",
            expected=["photon", "electron", "frequency", "threshold", "einstein", "work function", "quantized"],
            metadata={"topic": "quantum_mechanics", "difficulty": "medium"},
        ),
        BenchmarkCase(
            id="pqa_008",
            prompt="What is Planck's constant? Give its value and the context in which it appears.",
            expected=["6.626", "joule", "second", "quantum", "energy", "frequency"],
            metadata={"topic": "quantum_mechanics", "difficulty": "easy"},
        ),
        BenchmarkCase(
            id="pqa_009",
            prompt="What is the principle of conservation of energy? Give two examples.",
            expected=["energy", "created", "destroyed", "converted", "total", "constant"],
            metadata={"topic": "classical_mechanics", "difficulty": "easy"},
        ),
        BenchmarkCase(
            id="pqa_010",
            prompt="Explain wave-particle duality with examples from both light and matter.",
            expected=["wave", "particle", "electron", "diffraction", "double slit", "photon", "de broglie"],
            metadata={"topic": "quantum_mechanics", "difficulty": "medium"},
        ),
    ]

    def get_cases(self) -> List[BenchmarkCase]:
        return list(self._CASES)

    def score_response(self, case: BenchmarkCase, response: str) -> CaseResult:
        score = _kw_score(response, case.expected)
        matched = [kw for kw in case.expected if kw.lower() in response.lower()]
        return CaseResult(
            case_id=case.id,
            score=score,
            raw_output=response,
            expected=case.expected,
            details={
                "matched_keywords": matched,
                "total_keywords": len(case.expected),
                "matched_count": len(matched),
            },
        )

    def system_prompt(self) -> str:
        return (
            "You are a physics expert. Answer concisely and precisely. "
            "Include key terms, formulae, and units where relevant."
        )
