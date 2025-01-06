from typing import TypedDict


class AuthState(TypedDict):
    clinical_note: str
    retrieved_cases: list[dict]
    prompt: str
    classification: str
    raw_response: str
    confidence: float
    top_k: int
    prompt_config: str
    error: str | None
