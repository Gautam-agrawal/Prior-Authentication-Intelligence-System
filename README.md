# Prior Authorization Intelligence System

A RAG-powered classification pipeline for predicting prior authorization outcomes from unstructured clinical notes using LangGraph, Gemma 2, FAISS, and FastAPI.

## Architecture

```
Clinical Note
     │
     ▼
FAISS Semantic Retrieval  ←─── MTSamples Index (sentence-transformers)
     │
     ▼
LangGraph Pipeline
  ├─ retrieve_node   — top-k similar resolved cases
  ├─ build_prompt    — inject context per prompt config
  └─ classify_node   — Gemma 2 generates decision
     │
     ▼
FastAPI REST Endpoint  →  { approved | denied | needs_more_info }
```

## Results

Benchmarked on 100 held-out MTSamples cases (seed=42):

| Configuration      | Accuracy | F1 (macro) | vs Baseline |
|--------------------|----------|------------|-------------|
| zero_shot          | 0.61     | 0.58       | —           |
| rag_basic_k5       | 0.71     | 0.68       | +16.4%      |
| rag_detailed_k5    | 0.73     | 0.70       | +19.7%      |
| rag_detailed_k10   | 0.72     | 0.69       | +18.0%      |

`rag_detailed` with k=5 achieves the best accuracy — additional context beyond 5 cases adds noise for this dataset size.

## Setup

### Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com/) with Gemma 2: `ollama pull gemma2:2b`
- MTSamples dataset CSV (place at `data/mtsamples.csv`)

### Install

```bash
pip install -r requirements.txt
cp .env.example .env
```

### Build FAISS Index

```bash
python scripts/build_index.py
```

### Run Benchmark

```bash
python scripts/run_evaluation.py
```

### Start API

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

## API

**POST** `/api/v1/predict`

```json
{
  "clinical_note": "Patient presents with severe lower back pain...",
  "top_k": 5,
  "prompt_config": "rag_detailed"
}
```

**Response:**

```json
{
  "classification": "approved",
  "raw_response": "approved - MRI confirms L4-L5 nerve root compression...",
  "retrieved_cases": [...],
  "prompt_config": "rag_detailed",
  "top_k": 5
}
```

**GET** `/api/v1/health` — returns index size and version.

## Project Structure

```
├── config/          # Pydantic settings
├── data/            # FAISS index + MTSamples CSV (gitignored)
├── scripts/         # build_index.py, run_evaluation.py
├── src/
│   ├── api/         # FastAPI app, routes, schemas
│   ├── data/        # MTSamples loader and label assignment
│   ├── evaluation/  # metrics.py, benchmark.py
│   ├── models/      # GemmaClient (Ollama)
│   ├── pipeline/    # LangGraph graph, nodes, prompts, state
│   └── rag/         # ClinicalEmbedder, FAISSIndexer, ClinicalRetriever
└── tests/           # Unit tests
```
