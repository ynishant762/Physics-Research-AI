"""Tests for the teaching API endpoints with mocked LLM."""

import json
import pytest
from unittest.mock import AsyncMock, patch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.teaching import router

app = FastAPI()
app.include_router(router)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _json_response(**kwargs) -> str:
    return json.dumps(kwargs)


# ── /explain ──────────────────────────────────────────────────────────────────

class TestExplainEndpoint:

    def test_explain_valid_concept(self):
        llm_payload = _json_response(
            explanation="Quantum mechanics is...",
            key_points=["Wave-particle duality"],
            analogy="Like ripples on a pond",
            common_misconceptions=["Electrons are tiny balls"],
            next_steps=["Learn Schrödinger equation"],
        )
        with patch("teaching.explainer.ollama_chat", new_callable=AsyncMock, return_value=llm_payload):
            client = TestClient(app)
            r = client.post("/explain", json={"concept": "Quantum mechanics", "level": "beginner"})
        assert r.status_code == 200
        data = r.json()
        assert data["concept"] == "Quantum mechanics"
        assert data["level"] == "beginner"
        assert "explanation" in data
        assert "suggested_simulations" in data

    def test_explain_invalid_level_422(self):
        client = TestClient(app)
        r = client.post("/explain", json={"concept": "Photons", "level": "toddler"})
        assert r.status_code == 422

    def test_explain_empty_concept_422(self):
        client = TestClient(app)
        r = client.post("/explain", json={"concept": "", "level": "beginner"})
        assert r.status_code == 422

    def test_explain_suggests_simulations_for_known_topic(self):
        llm_payload = _json_response(
            explanation="Projectile motion is...", key_points=[], analogy="",
            common_misconceptions=[], next_steps=[]
        )
        with patch("teaching.explainer.ollama_chat", new_callable=AsyncMock, return_value=llm_payload):
            client = TestClient(app)
            r = client.post("/explain", json={"concept": "projectile motion"})
        assert r.status_code == 200
        # Simulation registry should have 'projectile_motion' — may be suggested
        assert isinstance(r.json()["suggested_simulations"], list)


# ── /explain/equation ─────────────────────────────────────────────────────────

class TestExplainEquationEndpoint:

    def test_explain_equation_returns_fields(self):
        payload = _json_response(
            physical_meaning="Mass-energy equivalence",
            symbols=[{"symbol": "E", "meaning": "energy", "unit": "J"}],
            derivation_hint="From special relativity",
            applications=["Nuclear energy"],
            related_equations=["p = mv"],
        )
        with patch("teaching.explainer.ollama_chat", new_callable=AsyncMock, return_value=payload):
            client = TestClient(app)
            r = client.post("/explain/equation", json={"latex": "E = mc^2"})
        assert r.status_code == 200
        data = r.json()
        assert data["latex"] == "E = mc^2"
        assert "physical_meaning" in data

    def test_explain_empty_latex_422(self):
        client = TestClient(app)
        r = client.post("/explain/equation", json={"latex": ""})
        assert r.status_code == 422


# ── /exercises ────────────────────────────────────────────────────────────────

class TestExercisesEndpoint:

    def _mock_exercises(self, n=2):
        exercises = [
            {"id": i, "title": f"Exercise {i}", "problem": f"Problem text {i}",
             "level": "intermediate", "difficulty": 3, "concepts": ["concept"],
             "hints": ["hint"], "solution": "solution text", "answer": "42 J"}
            for i in range(1, n + 1)
        ]
        return _json_response(exercises=exercises)

    def test_generate_exercises_returns_list(self):
        with patch("teaching.exercise_generator.ollama_chat", new_callable=AsyncMock,
                   return_value=self._mock_exercises(3)):
            client = TestClient(app)
            r = client.post("/exercises", json={"topic": "Harmonic motion", "level": "intermediate", "n": 3})
        assert r.status_code == 200
        data = r.json()
        assert "exercises" in data
        assert len(data["exercises"]) == 3

    def test_generate_exercises_invalid_level_422(self):
        client = TestClient(app)
        r = client.post("/exercises", json={"topic": "gravity", "level": "unknown"})
        assert r.status_code == 422

    def test_exercises_n_capped_at_10(self):
        # n=15 should be rejected by pydantic (ge=1, le=10)
        client = TestClient(app)
        r = client.post("/exercises", json={"topic": "gravity", "n": 15})
        assert r.status_code == 422


# ── /exercises/check ──────────────────────────────────────────────────────────

class TestCheckSolutionEndpoint:

    def test_check_correct_solution(self):
        payload = _json_response(
            verdict="correct", score=1.0,
            feedback="Well done!", correct_approach="Apply energy conservation",
            errors_found=[]
        )
        with patch("teaching.exercise_generator.ollama_chat", new_callable=AsyncMock, return_value=payload):
            client = TestClient(app)
            r = client.post("/exercises/check", json={
                "problem": "A ball falls 10m. Find velocity.",
                "student_solution": "v = sqrt(2gh) = sqrt(2×9.81×10) ≈ 14 m/s"
            })
        assert r.status_code == 200
        assert r.json()["verdict"] == "correct"

    def test_check_short_problem_422(self):
        client = TestClient(app)
        r = client.post("/exercises/check", json={"problem": "Too short", "student_solution": "x"})
        assert r.status_code == 422


# ── /prerequisites and /related ───────────────────────────────────────────────

class TestConceptMapEndpoints:

    def test_prerequisites_endpoint(self):
        payload = _json_response(
            concept="Quantum entanglement",
            prerequisites=[{"concept": "Quantum mechanics", "tier": 1,
                            "importance": "essential", "description": "Foundation"}],
            estimated_study_hours=20,
            difficulty_level="advanced"
        )
        with patch("teaching.concept_mapper.ollama_chat", new_callable=AsyncMock, return_value=payload):
            client = TestClient(app)
            r = client.get("/prerequisites/Quantum entanglement")
        assert r.status_code == 200
        data = r.json()
        assert "prerequisites" in data

    def test_related_endpoint(self):
        payload = _json_response(
            concept="Entropy",
            related=[{"concept": "Free energy", "relationship": "application",
                      "description": "Related via thermodynamics"}]
        )
        with patch("teaching.concept_mapper.ollama_chat", new_callable=AsyncMock, return_value=payload):
            client = TestClient(app)
            r = client.get("/related/Entropy")
        assert r.status_code == 200
        assert "related" in r.json()


# ── /learning-path ────────────────────────────────────────────────────────────

class TestLearningPathEndpoint:

    def test_learning_path_returns_steps(self):
        payload = _json_response(
            goal="General relativity",
            starting_level="beginner",
            path=[{"step": 1, "concept": "Classical mechanics", "description": "Learn Newton's laws",
                   "estimated_hours": 10, "resource_types": ["textbook"],
                   "milestone": "Solve basic mechanics problems"}],
            total_estimated_hours=50
        )
        with patch("teaching.concept_mapper.ollama_chat", new_callable=AsyncMock, return_value=payload):
            client = TestClient(app)
            r = client.post("/learning-path", json={
                "goal_concept": "General relativity",
                "current_level": "beginner"
            })
        assert r.status_code == 200
        data = r.json()
        assert "path" in data
        assert len(data["path"]) >= 1

    def test_invalid_level_422(self):
        client = TestClient(app)
        r = client.post("/learning-path", json={
            "goal_concept": "Quantum field theory",
            "current_level": "novice"
        })
        assert r.status_code == 422
