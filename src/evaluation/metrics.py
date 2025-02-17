from sklearn.metrics import accuracy_score, f1_score, classification_report
import numpy as np

LABELS = ["approved", "denied", "needs_more_info"]


def compute_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    accuracy = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)
    report = classification_report(y_true, y_pred, labels=LABELS, zero_division=0)

    return {
        "accuracy": round(accuracy, 4),
        "f1_macro": round(f1_macro, 4),
        "f1_weighted": round(f1_weighted, 4),
        "classification_report": report,
        "n_samples": len(y_true),
    }


def compute_retrieval_metrics(cases: list[dict]) -> dict:
    scores = [c.get("similarity_score", 0.0) for c in cases]
    if not scores:
        return {"mean_similarity": 0.0, "min_similarity": 0.0, "max_similarity": 0.0}

    return {
        "mean_similarity": round(float(np.mean(scores)), 4),
        "min_similarity": round(float(np.min(scores)), 4),
        "max_similarity": round(float(np.max(scores)), 4),
    }
