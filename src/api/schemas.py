from pydantic import BaseModel, Field
from typing import Literal


class AuthorizationRequest(BaseModel):
    clinical_note: str = Field(..., min_length=10, description="Unstructured clinical note text")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of similar cases to retrieve")
    prompt_config: Literal["zero_shot", "rag_basic", "rag_detailed"] = Field(
        default="rag_basic",
        description="Prompt configuration to use for classification",
    )


class RetrievedCase(BaseModel):
    medical_specialty: str
    description: str
    prior_auth_outcome: str
    similarity_score: float


class AuthorizationResponse(BaseModel):
    classification: Literal["approved", "denied", "needs_more_info"]
    raw_response: str
    retrieved_cases: list[RetrievedCase]
    prompt_config: str
    top_k: int


class HealthResponse(BaseModel):
    status: str
    version: str
    index_size: int
