"""Shared pytest fixtures."""

import json
from typing import Any, Dict
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


# ── LLM mock ──────────────────────────────────────────────────────────────────

def make_llm_response(data: Dict[str, Any]) -> str:
    """Serialize a dict as the JSON string an LLM would return."""
    return json.dumps(data)


@pytest.fixture
def mock_llm():
    """Patch ollama_chat to return a configurable JSON string."""
    with patch("utils.llm.ollama_chat", new_callable=AsyncMock) as m:
        m.return_value = json.dumps({"result": "mocked"})
        yield m


# ── Minimal FastAPI app fixtures ───────────────────────────────────────────────

@pytest.fixture
def simulation_client():
    """TestClient for the simulation router only (no lifespan)."""
    from api.simulation import router
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


@pytest.fixture
def teaching_client():
    """TestClient for the teaching router with LLM patched."""
    from api.teaching import router
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


@pytest.fixture
def verification_client():
    """TestClient for the verification router with vector_store=None."""
    from api.verification import router
    app = FastAPI()
    app.include_router(router)
    # Give app.state a stub so _engine(request) doesn't crash
    app.state.vector_store = None
    return TestClient(app)
