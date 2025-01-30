from langgraph.graph import StateGraph, START, END
from .state import AuthState
from .nodes import retrieve_node, build_prompt_node, classify_node, should_retrieve
from ..rag.retriever import ClinicalRetriever
from ..models.gemma_client import GemmaClient


def build_pipeline(retriever: ClinicalRetriever, gemma: GemmaClient):
    graph = StateGraph(AuthState)

    graph.add_node("retrieve", retrieve_node(retriever))
    graph.add_node("build_prompt", build_prompt_node)
    graph.add_node("classify", classify_node(gemma))

    graph.add_conditional_edges(
        START,
        should_retrieve,
        {
            "retrieve": "retrieve",
            "build_prompt": "build_prompt",
        },
    )
    graph.add_edge("retrieve", "build_prompt")
    graph.add_edge("build_prompt", "classify")
    graph.add_edge("classify", END)

    return graph.compile()
