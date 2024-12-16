import numpy as np
from .indexer import FAISSIndexer
from config.settings import get_settings

settings = get_settings()


class ClinicalRetriever:
    def __init__(self, indexer: FAISSIndexer | None = None):
        self.indexer = indexer or FAISSIndexer()

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        k = top_k or settings.faiss_top_k

        query_vec = self.indexer.embedder.embed_single(query).astype(np.float32)
        query_vec = query_vec.reshape(1, -1)

        scores, indices = self.indexer.index.search(query_vec, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                doc = self.indexer.documents[idx].copy()
                doc["similarity_score"] = float(score)
                results.append(doc)

        return results

    def load_index(self, path: str | None = None) -> None:
        self.indexer.load(path)
