from fastapi import APIRouter, Depends, HTTPException
from .schemas import AuthorizationRequest, AuthorizationResponse, HealthResponse, RetrievedCase
from ..pipeline.graph import build_pipeline
from ..rag.retriever import ClinicalRetriever
from ..models.gemma_client import GemmaClient
from config.settings import get_settings

router = APIRouter()
settings = get_settings()

_retriever: ClinicalRetriever | None = None
_pipeline = None


def get_pipeline():
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    return _pipeline


def init_pipeline(retriever: ClinicalRetriever, gemma: GemmaClient):
    global _retriever, _pipeline
    _retriever = retriever
    _pipeline = build_pipeline(retriever, gemma)


@router.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        index_size=_retriever.indexer.size if _retriever else 0,
    )


@router.post("/predict", response_model=AuthorizationResponse)
def predict_authorization(request: AuthorizationRequest, pipeline=Depends(get_pipeline)):
    initial_state = {
        "clinical_note": request.clinical_note,
        "retrieved_cases": [],
        "prompt": "",
        "classification": "",
        "raw_response": "",
        "confidence": 0.0,
        "top_k": request.top_k,
        "prompt_config": request.prompt_config,
        "error": None,
    }

    result = pipeline.invoke(initial_state)

    retrieved = [
        RetrievedCase(
            medical_specialty=c.get("medical_specialty", ""),
            description=c.get("description", ""),
            prior_auth_outcome=c.get("prior_auth_outcome", ""),
            similarity_score=c.get("similarity_score", 0.0),
        )
        for c in result.get("retrieved_cases", [])
    ]

    return AuthorizationResponse(
        classification=result["classification"],
        raw_response=result["raw_response"],
        retrieved_cases=retrieved,
        prompt_config=result["prompt_config"],
        top_k=result["top_k"],
    )
