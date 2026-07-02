"""Tests for the verification API endpoints."""

import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.verification import router

app = FastAPI()
app.include_router(router)
app.state.vector_store = None  # disable vector store for unit tests


# ── /consistency ──────────────────────────────────────────────────────────────
# This endpoint is fully deterministic — no mocks needed.

class TestConsistencyEndpoint:

    def test_clean_text_returns_score_one(self):
        client = TestClient(app)
        r = client.post("/consistency", json={"text": "Friction is proportional to normal force."})
        assert r.status_code == 200
        data = r.json()
        assert "consistency_score" in data
        assert data["consistency_score"] == pytest.approx(1.0)

    def test_speed_of_light_consistent(self):
        client = TestClient(app)
        r = client.post("/consistency", json={"text": "The speed of light is c = 2.998e8 m/s."})
        assert r.status_code == 200
        assert r.json()["issues_found"] == 0

    def test_short_text_422(self):
        client = TestClient(app)
        r = client.post("/consistency", json={"text": "x"})
        assert r.status_code == 422

    def test_structure_fields(self):
        client = TestClient(app)
        r = client.post("/consistency", json={"text": "Physics text about energy."})
        assert r.status_code == 200
        data = r.json()
        for key in ("consistency_score", "constant_checks", "bound_violations", "oom_warnings", "issues_found"):
            assert key in data


# ── /equations ────────────────────────────────────────────────────────────────

class TestEquationsEndpoint:

    def test_valid_equations(self):
        client = TestClient(app)
        r = client.post("/equations", json={"equations": [r"E = mc^2", r"F = ma"]})
        assert r.status_code == 200
        data = r.json()
        assert data["equations_checked"] == 2
        assert "consistency" in data

    def test_empty_equations_422(self):
        client = TestClient(app)
        r = client.post("/equations", json={"equations": []})
        assert r.status_code == 422


# ── /claim ────────────────────────────────────────────────────────────────────

class TestClaimEndpoint:

    def _patch_engine(self, verdict="supported", evidence_score=0.8):
        mock_engine = MagicMock()
        mock_engine.verify_claim = AsyncMock(return_value={
            "claim":          "test claim",
            "verdict":        verdict,
            "evidence_score": evidence_score,
            "consistency":    {"consistency_score": 1.0, "constant_checks": [],
                               "bound_violations": [], "oom_warnings": [], "issues_found": 0},
            "evidence":       {"supporting": [], "contradicting": [], "neutral": [],
                               "evidence_score": evidence_score, "papers_searched": 0},
        })
        return mock_engine

    def test_claim_returns_verdict(self):
        with patch("api.verification.get_engine", return_value=self._patch_engine("supported", 0.8)):
            client = TestClient(app)
            r = client.post("/claim", json={"claim": "The speed of light is constant in all frames."})
        assert r.status_code == 200
        data = r.json()
        assert "verdict" in data
        assert "evidence_score" in data
        assert "consistency" in data

    def test_short_claim_422(self):
        client = TestClient(app)
        r = client.post("/claim", json={"claim": "hi"})
        assert r.status_code == 422

    def test_n_evidence_out_of_range_422(self):
        client = TestClient(app)
        r = client.post("/claim", json={"claim": "A valid physics claim here.", "n_evidence": 50})
        assert r.status_code == 422


# ── /paper ────────────────────────────────────────────────────────────────────

class TestPaperEndpoint:

    def _patch_engine_paper(self):
        mock_engine = MagicMock()
        mock_engine.verify_paper = AsyncMock(return_value={
            "title":   "Test Paper",
            "claims":  [{"id": 1, "claim": "X is true", "verdict": "supported",
                         "evidence_score": 0.8, "supporting": [], "contradicting": []}],
            "summary": {"overall_verdict": "well-supported", "confidence_score": 0.8,
                        "summary": "Paper is well-supported.", "key_supported_claims": [],
                        "key_concerns": [], "recommendation": ""},
            "consistency": {"consistency_score": 1.0, "issues_found": 0},
        })
        return mock_engine

    def test_paper_verification_returns_structure(self):
        with patch("api.verification.get_engine", return_value=self._patch_engine_paper()):
            client = TestClient(app)
            r = client.post("/paper", json={
                "text": "This is a paper abstract with sufficient length to pass validation. " * 3,
                "title": "Test Paper",
            })
        assert r.status_code == 200
        data = r.json()
        assert "claims" in data
        assert "summary" in data
        assert "consistency" in data

    def test_short_text_422(self):
        client = TestClient(app)
        r = client.post("/paper", json={"text": "too short"})
        assert r.status_code == 422
