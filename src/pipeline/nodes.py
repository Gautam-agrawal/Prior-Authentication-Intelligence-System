from .state import AuthState
from .prompts import PROMPT_CONFIGS, format_retrieved_cases, RAG_TEMPLATE
from ..rag.retriever import ClinicalRetriever
from ..models.gemma_client import GemmaClient


def retrieve_node(retriever: ClinicalRetriever):
    def _retrieve(state: AuthState) -> AuthState:
        top_k = state.get("top_k", 5)
        cases = retriever.retrieve(state["clinical_note"], top_k=top_k)
        return {**state, "retrieved_cases": cases}
    return _retrieve


def build_prompt_node(state: AuthState) -> AuthState:
    config = state.get("prompt_config", "rag_basic")
    template = PROMPT_CONFIGS.get(config, RAG_TEMPLATE)

    if config == "zero_shot":
        prompt = template.format(clinical_note=state["clinical_note"])
    else:
        formatted = format_retrieved_cases(state.get("retrieved_cases", []))
        prompt = template.format(
            clinical_note=state["clinical_note"],
            retrieved_cases=formatted,
        )

    return {**state, "prompt": prompt}


def classify_node(gemma: GemmaClient):
    def _classify(state: AuthState) -> AuthState:
        result = gemma.classify(state["prompt"])
        return {
            **state,
            "classification": result["label"],
            "raw_response": result["raw_response"],
        }
    return _classify


def should_retrieve(state: AuthState) -> str:
    return "retrieve" if state.get("prompt_config", "rag_basic") != "zero_shot" else "build_prompt"
