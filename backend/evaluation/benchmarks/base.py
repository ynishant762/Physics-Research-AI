"""Abstract base class and data structures for all benchmarks."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class BenchmarkCase:
    id: str
    prompt: str
    expected: Any
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CaseResult:
    case_id: str
    score: float        # 0.0 – 1.0
    raw_output: str
    expected: Any
    details: Dict[str, Any] = field(default_factory=dict)


class BenchmarkBase(ABC):
    """Every benchmark implements these three methods."""

    name: str = ""
    description: str = ""
    category: str = ""

    @abstractmethod
    def get_cases(self) -> List[BenchmarkCase]:
        """Return the fixed test-case set (hardcoded, no I/O)."""
        ...

    @abstractmethod
    def score_response(self, case: BenchmarkCase, response: str) -> CaseResult:
        """Score one model response. Must be synchronous and deterministic."""
        ...

    def system_prompt(self) -> str:
        return ""

    def temperature(self) -> float:
        return 0.0
