"""Shared result types for the Physics Engine."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        return super().default(obj)


@dataclass
class ConvergenceInfo:
    """Diagnostics for any iterative method."""

    converged: bool
    iterations: int
    final_residual: float
    residual_history: list[float] = field(default_factory=list)
    tolerance_used: float = 1e-10
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PhysicsResult:
    """
    Uniform return type for every physics engine function.

    Designed for LLM agent consumption: numerical outputs, accuracy info,
    governing equations, and file paths for visualisations — all in one object.
    """

    function_name: str
    equation_latex: str                         # Governing equation in LaTeX
    parameters: dict[str, Any]                  # Input parameters as supplied
    numerical_result: Any                        # Primary result
    arrays: dict[str, list] = field(default_factory=dict)
    scalars: dict[str, float] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)
    error_estimate: float | None = None
    analytical_value: Any | None = None
    error_vs_analytical: float | None = None     # |num - exact| / |exact|
    convergence: ConvergenceInfo | None = None
    assumptions: list[str] = field(default_factory=list)
    plot_path: str | None = None
    animation_path: str | None = None
    csv_path: str | None = None
    accuracy_statement: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return json.loads(json.dumps(d, cls=_NumpyEncoder))

    def build_accuracy_statement(self) -> "PhysicsResult":
        if self.error_vs_analytical is not None:
            self.accuracy_statement = (
                f"Validated against analytical solution — "
                f"relative error = {self.error_vs_analytical:.2e}."
            )
        elif self.error_estimate is not None:
            self.accuracy_statement = f"Estimated numerical error: {self.error_estimate:.2e}."
        elif self.convergence is not None:
            c = self.convergence
            if c.converged:
                self.accuracy_statement = (
                    f"Converged in {c.iterations} iterations; "
                    f"final residual = {c.final_residual:.2e}."
                )
            else:
                self.accuracy_statement = (
                    f"WARNING: did not converge after {c.iterations} iterations "
                    f"(residual = {c.final_residual:.2e})."
                )
        else:
            self.accuracy_statement = "No error estimate available."
        return self
