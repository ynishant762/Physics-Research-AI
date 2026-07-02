"""Scientific verification benchmark — TRUE/FALSE classification accuracy."""

import re
from typing import List

from evaluation.benchmarks.base import BenchmarkBase, BenchmarkCase, CaseResult


def _extract_verdict(response: str) -> str:
    """Extract the first TRUE or FALSE verdict from a response."""
    upper = response.upper()
    # Check first 50 characters for a direct answer
    prefix = upper[:50]
    if "TRUE" in prefix:
        return "TRUE"
    if "FALSE" in prefix:
        return "FALSE"
    # Fallback: search anywhere in response
    m = re.search(r"\b(TRUE|FALSE)\b", upper)
    return m.group(1) if m else ""


class ScientificVerificationBenchmark(BenchmarkBase):
    name = "Scientific Verification"
    description = "Verify physics statements as TRUE or FALSE. Scored by classification accuracy."
    category = "scientific_verification"

    _CASES = [
        # TRUE statements
        BenchmarkCase(
            id="sv_001",
            prompt="Is this statement correct? Answer TRUE or FALSE and briefly justify.\nStatement: 'The speed of light in vacuum is approximately 3 × 10⁸ m/s.'",
            expected="TRUE",
            metadata={"label": True, "topic": "special_relativity"},
        ),
        BenchmarkCase(
            id="sv_002",
            prompt="Is this statement correct? Answer TRUE or FALSE and briefly justify.\nStatement: 'Electrons have a negative electric charge.'",
            expected="TRUE",
            metadata={"label": True, "topic": "atomic_physics"},
        ),
        BenchmarkCase(
            id="sv_003",
            prompt="Is this statement correct? Answer TRUE or FALSE and briefly justify.\nStatement: 'The second law of thermodynamics states that entropy of an isolated system never decreases.'",
            expected="TRUE",
            metadata={"label": True, "topic": "thermodynamics"},
        ),
        BenchmarkCase(
            id="sv_004",
            prompt="Is this statement correct? Answer TRUE or FALSE and briefly justify.\nStatement: 'The Pauli exclusion principle states that no two fermions can occupy the same quantum state simultaneously.'",
            expected="TRUE",
            metadata={"label": True, "topic": "quantum_mechanics"},
        ),
        BenchmarkCase(
            id="sv_005",
            prompt="Is this statement correct? Answer TRUE or FALSE and briefly justify.\nStatement: 'Gravitational waves travel at the speed of light.'",
            expected="TRUE",
            metadata={"label": True, "topic": "general_relativity"},
        ),
        BenchmarkCase(
            id="sv_006",
            prompt="Is this statement correct? Answer TRUE or FALSE and briefly justify.\nStatement: 'Protons and neutrons are composed of quarks held together by the strong nuclear force.'",
            expected="TRUE",
            metadata={"label": True, "topic": "particle_physics"},
        ),
        # FALSE statements
        BenchmarkCase(
            id="sv_007",
            prompt="Is this statement correct? Answer TRUE or FALSE and briefly justify.\nStatement: 'Photons have a non-zero rest mass.'",
            expected="FALSE",
            metadata={"label": False, "topic": "special_relativity"},
        ),
        BenchmarkCase(
            id="sv_008",
            prompt="Is this statement correct? Answer TRUE or FALSE and briefly justify.\nStatement: 'The Bohr model of the atom correctly predicts the spectrum of multi-electron atoms.'",
            expected="FALSE",
            metadata={"label": False, "topic": "atomic_physics"},
        ),
        BenchmarkCase(
            id="sv_009",
            prompt="Is this statement correct? Answer TRUE or FALSE and briefly justify.\nStatement: 'Absolute zero temperature (0 K) can be reached in a finite number of cooling steps according to the Third Law of Thermodynamics.'",
            expected="FALSE",
            metadata={"label": False, "topic": "thermodynamics"},
        ),
        BenchmarkCase(
            id="sv_010",
            prompt="Is this statement correct? Answer TRUE or FALSE and briefly justify.\nStatement: 'Quantum entanglement can be used to transmit information faster than the speed of light.'",
            expected="FALSE",
            metadata={"label": False, "topic": "quantum_mechanics"},
        ),
        BenchmarkCase(
            id="sv_011",
            prompt="Is this statement correct? Answer TRUE or FALSE and briefly justify.\nStatement: 'In special relativity, mass is invariant under Lorentz transformation.'",
            expected="FALSE",
            metadata={"label": False, "topic": "special_relativity"},
        ),
        BenchmarkCase(
            id="sv_012",
            prompt="Is this statement correct? Answer TRUE or FALSE and briefly justify.\nStatement: 'The electric field inside a conductor is non-zero in electrostatic equilibrium.'",
            expected="FALSE",
            metadata={"label": False, "topic": "electromagnetism"},
        ),
    ]

    def get_cases(self) -> List[BenchmarkCase]:
        return list(self._CASES)

    def score_response(self, case: BenchmarkCase, response: str) -> CaseResult:
        predicted = _extract_verdict(response)
        correct = (predicted == case.expected)
        score = 1.0 if correct else 0.0
        return CaseResult(
            case_id=case.id,
            score=score,
            raw_output=response,
            expected=case.expected,
            details={
                "predicted": predicted,
                "expected": case.expected,
                "correct": correct,
            },
        )

    def system_prompt(self) -> str:
        return (
            "You are a physics professor and fact-checker. "
            "Begin your response with TRUE or FALSE, then give a brief justification."
        )
