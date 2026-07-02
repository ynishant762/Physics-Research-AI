"""Differential equations benchmark — solution method and form keywords."""

from typing import List

from evaluation.benchmarks.base import BenchmarkBase, BenchmarkCase, CaseResult


def _kw_score(response: str, keywords: List[str]) -> float:
    text = response.lower()
    if not keywords:
        return 1.0
    hits = sum(1 for kw in keywords if kw.lower() in text)
    return hits / len(keywords)


class DiffEquationsBenchmark(BenchmarkBase):
    name = "Differential Equations"
    description = "ODE/PDE problems scored by solution method and form keyword coverage."
    category = "diff_equations"

    _CASES = [
        BenchmarkCase(
            id="de_001",
            prompt=(
                "Solve the separable ODE: dy/dx = xy. "
                "Show the separation of variables method and give the general solution."
            ),
            expected=["separate", "dy/y", "x dx", "integrate", "ln", "e^", "general", "constant"],
            metadata={"type": "separable", "difficulty": "easy"},
        ),
        BenchmarkCase(
            id="de_002",
            prompt=(
                "Solve the first-order linear ODE: dy/dx + 2y = 4. "
                "Use the integrating factor method."
            ),
            expected=["integrating factor", "e^", "2x", "y", "general", "particular", "homogeneous"],
            metadata={"type": "first_order_linear", "difficulty": "easy"},
        ),
        BenchmarkCase(
            id="de_003",
            prompt=(
                "What is the general solution to the simple harmonic oscillator ODE: "
                "d²x/dt² + ω²x = 0? Describe the physical meaning."
            ),
            expected=["sin", "cos", "angular frequency", "amplitude", "oscillation", "omega", "periodic"],
            metadata={"type": "harmonic_oscillator", "difficulty": "medium"},
        ),
        BenchmarkCase(
            id="de_004",
            prompt=(
                "State the heat equation in 1D. What type of PDE is it, "
                "and what boundary conditions are typically applied?"
            ),
            expected=["partial", "temperature", "time", "second derivative", "parabolic", "dirichlet", "neumann"],
            metadata={"type": "heat_equation", "difficulty": "medium"},
        ),
        BenchmarkCase(
            id="de_005",
            prompt=(
                "Write the 1D wave equation and explain the significance of the constant c."
            ),
            expected=["wave", "speed", "second order", "hyperbolic", "propagation", "d²u", "c^2"],
            metadata={"type": "wave_equation", "difficulty": "medium"},
        ),
        BenchmarkCase(
            id="de_006",
            prompt=(
                "Solve the exponential growth/decay ODE: dN/dt = kN. "
                "Give the general solution and the condition for growth vs decay."
            ),
            expected=["exponential", "e^(kt)", "initial condition", "k > 0", "k < 0", "N0", "general"],
            metadata={"type": "exponential_growth", "difficulty": "easy"},
        ),
        BenchmarkCase(
            id="de_007",
            prompt=(
                "What is a Bernoulli differential equation? Give an example and describe "
                "the substitution used to solve it."
            ),
            expected=["bernoulli", "nonlinear", "substitution", "v = y^", "linearize", "power"],
            metadata={"type": "bernoulli", "difficulty": "hard"},
        ),
        BenchmarkCase(
            id="de_008",
            prompt=(
                "Describe what it means for a first-order ODE M(x,y)dx + N(x,y)dy = 0 "
                "to be exact, and how you solve it."
            ),
            expected=["partial derivative", "exact", "potential function", "dM/dy", "dN/dx", "integrate", "F(x,y)"],
            metadata={"type": "exact_equations", "difficulty": "hard"},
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
                "matched_count": len(matched),
                "total_keywords": len(case.expected),
            },
        )

    def system_prompt(self) -> str:
        return (
            "You are a mathematics and physics professor. "
            "Show step-by-step solutions to differential equations with clear notation."
        )
