"""Teaching API — concept explanation, exercises, prerequisites, learning paths."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Path, Query
from pydantic import BaseModel, Field

from teaching.explainer import get_explainer
from teaching.exercise_generator import get_generator
from teaching.concept_mapper import get_mapper

router = APIRouter()

_VALID_LEVELS = {"beginner", "intermediate", "advanced", "expert"}


# ── Request models ─────────────────────────────────────────────────────────────

class ExplainRequest(BaseModel):
    concept: str = Field(..., min_length=1, max_length=300)
    level: str = "intermediate"
    context: Optional[str] = Field(None, max_length=1000)

class EquationRequest(BaseModel):
    latex: str = Field(..., min_length=1, max_length=1000)
    context: Optional[str] = Field(None, max_length=1000)

class AnalogyRequest(BaseModel):
    concept: str = Field(..., min_length=1, max_length=300)
    audience: str = "general"

class SocraticRequest(BaseModel):
    concept: str = Field(..., min_length=1, max_length=300)
    n: int = Field(5, ge=1, le=10)

class ExerciseRequest(BaseModel):
    topic: str = Field(..., min_length=1, max_length=300)
    level: str = "intermediate"
    n: int = Field(3, ge=1, le=10)

class PaperExerciseRequest(BaseModel):
    abstract: str = Field(..., min_length=10, max_length=3000)
    title: str = ""
    level: str = "advanced"
    n: int = Field(3, ge=1, le=10)

class CheckRequest(BaseModel):
    problem: str = Field(..., min_length=10, max_length=2000)
    student_solution: str = Field(..., min_length=1, max_length=3000)

class LearningPathRequest(BaseModel):
    goal_concept: str = Field(..., min_length=1, max_length=300)
    current_level: str = "beginner"

class LessonPlanRequest(BaseModel):
    topic: str = Field(..., min_length=1, max_length=300)
    level: str = "intermediate"
    duration_minutes: int = Field(60, ge=15, le=300)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _validate_level(level: str) -> str:
    l = level.lower()
    if l not in _VALID_LEVELS:
        raise HTTPException(
            status_code=422,
            detail=f"level must be one of: {', '.join(sorted(_VALID_LEVELS))}",
        )
    return l


# ── Explanation endpoints ──────────────────────────────────────────────────────

@router.post("/explain")
async def explain_concept(body: ExplainRequest):
    """
    Explain a physics concept at the requested audience level.
    Returns structured JSON with explanation, key points, analogy, misconceptions,
    next-step suggestions, and relevant simulations.
    """
    level = _validate_level(body.level)
    explainer = get_explainer()
    result = await explainer.explain_concept(
        concept=body.concept,
        level=level,
        context=body.context,
    )
    try:
        result["suggested_simulations"] = explainer.suggest_simulations(body.concept)
    except Exception:
        result["suggested_simulations"] = []
    return result


@router.post("/explain/equation")
async def explain_equation(body: EquationRequest):
    """Explain the physical meaning and symbol breakdown of a LaTeX equation."""
    return await get_explainer().explain_equation(
        latex=body.latex,
        context=body.context,
    )


@router.post("/analogy")
async def generate_analogy(body: AnalogyRequest):
    """Generate an intuitive everyday analogy for a physics concept."""
    return await get_explainer().generate_analogy(
        concept=body.concept,
        audience=body.audience,
    )


@router.post("/questions")
async def socratic_questions(body: SocraticRequest):
    """
    Generate Socratic questions to deepen understanding of a physics concept,
    progressing from recall through synthesis.
    """
    return await get_explainer().socratic_questions(
        concept=body.concept,
        n=body.n,
    )


# ── Exercise endpoints ─────────────────────────────────────────────────────────

@router.post("/exercises")
async def generate_exercises(body: ExerciseRequest):
    """
    Generate physics practice problems on a topic at the specified level.
    Each exercise includes a problem statement, hints, worked solution, and answer.
    """
    level = _validate_level(body.level)
    return await get_generator().generate_exercises(
        topic=body.topic,
        level=level,
        n=body.n,
    )


@router.post("/exercises/from-paper")
async def exercises_from_paper(body: PaperExerciseRequest):
    """Derive practice exercises from a paper's abstract and title."""
    level = _validate_level(body.level)
    return await get_generator().generate_from_paper(
        abstract=body.abstract,
        title=body.title,
        level=level,
        n=body.n,
    )


@router.post("/exercises/check")
async def check_solution(body: CheckRequest):
    """
    Evaluate a student's solution to a physics problem.
    Returns a verdict (correct/partial/incorrect), a score, detailed feedback,
    and a description of any errors found.
    """
    return await get_generator().check_solution(
        problem=body.problem,
        student_solution=body.student_solution,
    )


# ── Concept mapping endpoints ──────────────────────────────────────────────────

@router.get("/prerequisites/{concept}")
async def get_prerequisites(
    concept: str = Path(..., min_length=1, max_length=200),
):
    """
    Return prerequisite concepts for mastering the given concept,
    organised by learning tier and importance.
    """
    return await get_mapper().get_prerequisites(concept)


@router.get("/related/{concept}")
async def get_related(
    concept: str = Path(..., min_length=1, max_length=200),
):
    """Return related physics concepts and their relationships to the given concept."""
    return await get_mapper().get_related_concepts(concept)


@router.post("/learning-path")
async def build_learning_path(body: LearningPathRequest):
    """
    Build a structured, step-by-step learning path to master a goal concept
    starting from the student's current level.
    Each step includes estimated study hours, resource types, and a milestone.
    """
    level = body.current_level.lower()
    if level not in {"beginner", "intermediate", "advanced"}:
        raise HTTPException(
            status_code=422,
            detail="current_level must be: beginner, intermediate, or advanced",
        )
    return await get_mapper().build_learning_path(
        goal_concept=body.goal_concept,
        current_level=level,
    )


@router.post("/lesson-plan")
async def generate_lesson_plan(body: LessonPlanRequest):
    """
    Generate a structured lesson plan for teaching a physics topic.
    Returns objectives, timed sections, and suggested activities.
    """
    from utils.llm import ollama_chat
    import json, re

    level = _validate_level(body.level)

    prompt = (
        f"Topic: {body.topic}\n"
        f"Audience level: {level}\n"
        f"Total duration: {body.duration_minutes} minutes\n\n"
        "Create a detailed lesson plan. Respond ONLY with valid JSON:\n"
        "{\n"
        '  "title": "lesson title",\n'
        '  "objectives": ["objective 1", "objective 2"],\n'
        '  "sections": [\n'
        '    {"title": "Introduction", "duration": 10, "content": "description"},\n'
        '    {"title": "Core Concept", "duration": 20, "content": "description"}\n'
        "  ],\n"
        '  "assessment": "how to assess understanding",\n'
        '  "materials": ["item 1"]\n'
        "}"
    )

    raw = await ollama_chat(prompt, task_type="balanced")

    text = raw.strip()
    for fence in ("```json", "```"):
        if text.startswith(fence):
            text = text[len(fence):]
    if text.endswith("```"):
        text = text[:-3]
    try:
        result = json.loads(text.strip())
    except Exception:
        m = re.search(r"\{[\s\S]*\}", text)
        result = json.loads(m.group()) if m else {}

    result.setdefault("title", body.topic)
    result.setdefault("objectives", [])
    result.setdefault("sections", [])
    result["topic"] = body.topic
    result["level"] = level
    result["duration_minutes"] = body.duration_minutes
    return result
