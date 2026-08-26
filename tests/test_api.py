import pytest
from fastapi.testclient import TestClient

from medrag.serve.api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert "pubmed" in body["sources"]
    assert "extractive" in body["backends"]


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "x"},
        {"question": "metformin dosing", "sources": ["not-a-source"]},
        {"question": "metformin dosing", "per_source": 0},
        {"question": "metformin dosing", "per_source": 99},
        {"question": "metformin dosing", "backend": "magic"},
        {},
    ],
)
def test_bad_requests_are_rejected(client, payload):
    assert client.post("/ask", json=payload).status_code == 422
