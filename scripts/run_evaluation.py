#!/usr/bin/env python3
import sys
import random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.mtsamples import load_mtsamples, assign_prior_auth_outcomes, prepare_documents
from src.rag.retriever import ClinicalRetriever
from src.models.gemma_client import GemmaClient
from src.evaluation.benchmark import BenchmarkRunner
from config.settings import get_settings

settings = get_settings()

EVAL_N = 100
SEED = 42


def main():
    print("Loading evaluation samples...")
    df = load_mtsamples()
    df = assign_prior_auth_outcomes(df)
    docs = prepare_documents(df)

    random.seed(SEED)
    samples = random.sample(docs, min(EVAL_N, len(docs)))
    print(f"  {len(samples)} samples selected")

    print("Loading FAISS index...")
    retriever = ClinicalRetriever()
    retriever.load_index()

    print("Running benchmark...")
    with GemmaClient() as gemma:
        runner = BenchmarkRunner(retriever=retriever, gemma=gemma)
        results = runner.run(samples)

    baseline = results.get("zero_shot", {}).get("accuracy", 0.0)
    best_key, best = max(
        ((k, v) for k, v in results.items() if k != "zero_shot"),
        key=lambda x: x[1]["accuracy"],
    )
    improvement = (best["accuracy"] - baseline) / baseline * 100 if baseline else 0
    print(f"\nBest config: {best_key}  ({improvement:+.1f}% over zero-shot)")


if __name__ == "__main__":
    main()
