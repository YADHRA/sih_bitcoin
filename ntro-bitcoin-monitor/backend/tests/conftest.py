"""Shared fixtures for backend endpoint tests. Session-scoped client because
building the ScoringService (SHAP explainer + per-entity SHAP cache) is
expensive - do it once for the whole test session, not per test."""

import os

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("API_KEY", "test-key-for-pytest-only")

from backend.app.main import app  # noqa: E402 (must follow the env var default above)

API_KEY = os.environ["API_KEY"]


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def auth_headers():
    return {"Authorization": f"Bearer {API_KEY}"}
