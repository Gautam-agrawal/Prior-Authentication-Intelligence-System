import json
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

from ..rag.retriever import ClinicalRetriever
from ..models.gemma_client import GemmaClient
from ..pipeline.graph import build_pipeline
from .metrics import compute_metrics, compute_retrieval_metrics
from config.settings import get_settings

settings = get_settings()

TOP_K_VALUES = [3, 5, 10]
PROMPT_CONFIGS = ["zero_shot", "rag_basic", "rag_detailed"]


class BenchmarkRunner:
    def __init__(self, retriever: ClinicalRetriever, gemma: GemmaClient):
        self.retriever = retriever
        self.gemma = gemma

    def run(self, samples: list[dict], output_dir: str = "results") -> dict:
        all_results = {}

        for prompt_config in PROMPT_CONFIGS:
            top_k_range = TOP_K_VALUES if prompt_config != "zero_shot" else [0]

            for top_k in top_k_range:
                key = f"{prompt_config}_k{top_k}" if prompt_config != "zero_shot" else "zero_shot"
                print(f"\nRunning: {key}")

                pipeline = build_pipeline(self.retriever, self.gemma)
                y_true, y_pred, retrieval_cases = [], [], []

                for sample in tqdm(samples, desc=key):
                    state = {
                        "clinical_note": sample["text"],
                        "retrieved_cases": [],
                        "prompt": "",
                        "classification": "",
                        "raw_response": "",
                        "confidence": 0.0,
                        "top_k": top_k,
                        "prompt_config": prompt_config,
                        "error": None,
                    }
                    result = pipeline.invoke(state)
                    y_true.append(sample["prior_auth_outcome"])
                    y_pred.append(result["classification"])
                    retrieval_cases.extend(result.get("retrieved_cases", []))

                all_results[key] = {
                    **compute_metrics(y_true, y_pred),
                    **compute_retrieval_metrics(retrieval_cases),
                    "top_k": top_k,
                    "prompt_config": prompt_config,
                }

        self._save(all_results, output_dir)
        return all_results

    def _save(self, results: dict, output_dir: str) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = out / f"benchmark_{ts}.json"

        with open(path, "w") as f:
            json.dump(results, f, indent=2)

        print(f"\nSaved to {path}")
        self._print_summary(results)

    def _print_summary(self, results: dict) -> None:
        baseline = results.get("zero_shot", {}).get("accuracy", 0.0)
        print("\n" + "=" * 60)
        print("BENCHMARK SUMMARY")
        print("=" * 60)
        for key, m in sorted(results.items(), key=lambda x: x[1]["accuracy"], reverse=True):
            acc = m["accuracy"]
            delta = f" (+{(acc - baseline) / baseline * 100:.1f}% vs baseline)" if key != "zero_shot" and baseline else ""
            print(f"{key:30s}  acc={acc:.4f}  f1={m['f1_macro']:.4f}{delta}")
