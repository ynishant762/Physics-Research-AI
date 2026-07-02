"""Teaching layer — concept explanation, exercise generation, concept mapping."""

from teaching.explainer import PhysicsExplainer, get_explainer
from teaching.exercise_generator import ExerciseGenerator, get_generator
from teaching.concept_mapper import ConceptMapper, get_mapper

__all__ = [
    "PhysicsExplainer", "get_explainer",
    "ExerciseGenerator", "get_generator",
    "ConceptMapper", "get_mapper",
]
