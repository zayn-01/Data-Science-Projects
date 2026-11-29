"""
Shared pytest fixtures for the IEEE-CIS Fraud Detection test suite.
"""

import pytest
from fastapi.testclient import TestClient

from app.api import app


@pytest.fixture(scope="session")
def api_client():
    """Session-scoped FastAPI test client (loads model once for all tests)."""
    with TestClient(app) as client:
        yield client
