"""Exercise generator — produce physics problems from topics or paper abstracts."""

from typing import Any, Dict, Optional

from utils.llm import ollama_chat
from teaching.explainer import _parse_json

_LEVELS = {"beginner", "intermediate", "advanced", "expert"}

_EXERCISE_SYSTEM = """\
You are a physics professor creating exam-quality practice problems.
Generate exercises appropriate for the specified level and topic.

Each exercise must include a clear problem statement, step-by-step solution,
the physics concepts tested, difficulty rating (1–5), and helpful hints.

Respond ONLY with valid JSON:
{
  "exercises": [
    {
      "id": 1,
      "title": "brief title",
      "problem": "full problem statement with numerical values where appropriate",
      "level": "beginner|intermediate|advanced|expert",
      "difficulty": 3,
      "concepts": ["concept1", "concept2"],
      "hints": ["hint 1", "hint 2"],
      "solution": "step-by-step worked solution",
      "answer": "final numerical or symbolic answer with units"
    }
  ]
}\
"""

_CHECK_SYSTEM = """\
You are a physics professor evaluating a student's solution.
Determine whether it is correct, partially correct, or incorrect.
Identify the exact step where any error occurs and explain the correct approach.

Respond ONLY with valid JSON:
{
  "verdict": "correct|partial|incorrect",
  "score": 0.85,
  "feedback": "detailed, constructive feedback",
  "correct_approach": "brief description of the correct method",
  "errors_found": ["description of error 1 if any"]
}\
"""


class ExerciseGenerator:

    async def generate_exercises(
        self,
        topic: str,
        level: str = "intermediate",
        n: int = 3,
        task_type: str = "deep",
    ) -> Dict[str, Any]:
        level = level.lower() if level.lower() in _LEVELS else "intermediate"
        n = max(1, min(n, 10))

        raw = await ollama_chat(
            f"Topic: {topic}\nLevel: {level}\nGenerate {n} physics exercises.",
            system=_EXERCISE_SYSTEM,
            task_type=task_type,
        )
        result = _parse_json(raw, {"exercises": []})
        result.setdefault("exercises", [])
        result["topic"] = topic
        result["level"] = level
        return result

    async def generate_from_paper(
        self,
        abstract: str,
        title: str = "",
        level: str = "advanced",
        n: int = 3,
        task_type: str = "deep",
    ) -> Dict[str, Any]:
        level = level.lower() if level.lower() in _LEVELS else "advanced"
        n = max(1, min(n, 10))

        header = f"Paper: {title}\n\n" if title else ""
        content = f"{header}Abstract:\n{abstract[:1500]}"

        raw = await ollama_chat(
            f"{content}\n\nLevel: {level}\nGenerate {n} exercises based on the physics in this paper.",
            system=_EXERCISE_SYSTEM,
            task_type=task_type,
        )
        result = _parse_json(raw, {"exercises": []})
        result.setdefault("exercises", [])
        result["source"] = "paper"
        result["level"] = level
        return result

    async def check_solution(
        self,
        problem: str,
        student_solution: str,
        task_type: str = "balanced",
    ) -> Dict[str, Any]:
        raw = await ollama_chat(
            f"Problem:\n{problem}\n\nStudent's solution:\n{student_solution}",
            system=_CHECK_SYSTEM,
            task_type=task_type,
        )
        return _parse_json(raw, {
            "verdict": "unknown",
            "score": 0.0,
            "feedback": raw,
            "correct_approach": "",
            "errors_found": [],
        })


_generator: Optional[ExerciseGenerator] = None


def get_generator() -> ExerciseGenerator:
    global _generator
    if _generator is None:
        _generator = ExerciseGenerator()
    return _generator
