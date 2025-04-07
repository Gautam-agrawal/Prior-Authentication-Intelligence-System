import pytest
from unittest.mock import MagicMock
from src.pipeline.state import AuthState
from src.pipeline.nodes import build_prompt_node, retrieve_node, classify_node


@pytest.fixture
def base_state() -> AuthState:
    return {
        "clinical_note": "Patient presents with severe lower back pain radiating to left leg. "
                         "MRI shows L4-L5 disc herniation with nerve root compression.",
        "retrieved_cases": [],
        "prompt": "",
        "classification": "",
        "raw_response": "",
        "confidence": 0.0,
        "top_k": 5,
        "prompt_config": "rag_basic",
        "error": None,
    }


def test_build_prompt_zero_shot_contains_note(base_state):
    state = {**base_state, "prompt_config": "zero_shot"}
    result = build_prompt_node(state)
    assert base_state["clinical_note"] in result["prompt"]
    assert "approved" in result["prompt"]


def test_build_prompt_rag_includes_cases(base_state):
    state = {
        **base_state,
        "retrieved_cases": [
            {
                "medical_specialty": "Orthopedic",
                "description": "Lumbar disc herniation",
                "prior_auth_outcome": "approved",
                "similarity_score": 0.92,
            }
        ],
    }
    result = build_prompt_node(state)
    assert "Orthopedic" in result["prompt"]


def test_retrieve_node_passes_top_k(base_state):
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [
        {"medical_specialty": "Cardiology", "description": "Test", "prior_auth_outcome": "approved", "similarity_score": 0.8}
    ]

    node = retrieve_node(mock_retriever)
    result = node(base_state)

    mock_retriever.retrieve.assert_called_once_with(base_state["clinical_note"], top_k=5)
    assert len(result["retrieved_cases"]) == 1


def test_classify_node_maps_label(base_state):
    mock_gemma = MagicMock()
    mock_gemma.classify.return_value = {"label": "approved", "raw_response": "approved - clinically indicated"}

    node = classify_node(mock_gemma)
    result = node({**base_state, "prompt": "test prompt"})

    assert result["classification"] == "approved"
    assert "clinically indicated" in result["raw_response"]
