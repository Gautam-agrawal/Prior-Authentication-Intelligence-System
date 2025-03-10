#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.mtsamples import load_mtsamples, assign_prior_auth_outcomes, prepare_documents
from src.rag.embedder import ClinicalEmbedder
from src.rag.indexer import FAISSIndexer
from config.settings import get_settings

settings = get_settings()


def main():
    print("Loading MTSamples dataset...")
    df = load_mtsamples()
    df = assign_prior_auth_outcomes(df)
    print(f"  {len(df)} samples | {df['medical_specialty'].nunique()} specialties")

    docs = prepare_documents(df)
    print(f"  {len(docs)} documents prepared")

    print("Building FAISS index...")
    embedder = ClinicalEmbedder()
    indexer = FAISSIndexer(embedder=embedder)
    indexer.build(docs)

    indexer.save()
    dim = embedder.model.get_sentence_embedding_dimension()
    print(f"Done. {indexer.size} vectors (dim={dim}) saved to {settings.faiss_index_path}")


if __name__ == "__main__":
    main()
