import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch


@pytest.fixture
def mock_pipeline():
    p = MagicMock()
    p.invoke.return_value = {
        "classification": "approved",
        "raw_response": "approved - MRI confirms L4-L5 nerve root compression",
        "retrieved_cases": [
            {
                "medical_specialty": "Orthopedic",
                "description": "Lumbar disc herniation",
                "prior_auth_outcome": "approved",
                "similarity_score": 0.91,
            }
        ],
        "prompt_config": "rag_basic",
        "top_k": 5,
    }
    return p


@pytest.fixture
def mock_retriever():
    r = MagicMock()
    r.indexer.size = 4999
    return r


@pytest.fixture
def client(mock_pipeline, mock_retriever):
    with patch("src.api.routes._pipeline", mock_pipeline), \
         patch("src.api.routes._retriever", mock_retriever):
        from src.api.main import app
        yield TestClient(app)


def test_health(client):
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["index_size"] == 4999


def test_predict_valid(client):
    resp = client.post(
        "/api/v1/predict",
        json={
            "clinical_note": "Patient presents with severe chest pain and ST elevation on ECG.",
            "top_k": 5,
            "prompt_config": "rag_basic",
        },
    )
    assert resp.status_code == 200
    assert resp.json()["classification"] in ["approved", "denied", "needs_more_info"]


def test_predict_note_too_short(client):
    resp = client.post(
        "/api/v1/predict",
        json={"clinical_note": "short", "top_k": 5, "prompt_config": "rag_basic"},
    )
    assert resp.status_code == 422
