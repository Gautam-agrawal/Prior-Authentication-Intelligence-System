import faiss
import numpy as np
import pickle
from pathlib import Path
from .embedder import ClinicalEmbedder
from config.settings import get_settings

settings = get_settings()


class FAISSIndexer:
    def __init__(self, embedder: ClinicalEmbedder | None = None):
        self.embedder = embedder or ClinicalEmbedder()
        self.index: faiss.Index | None = None
        self.documents: list[dict] = []

    def build(self, documents: list[dict], text_field: str = "text") -> None:
        texts = [doc[text_field] for doc in documents]
        embeddings = self.embedder.embed(texts)

        dim = embeddings.shape[1]
        # IndexFlatIP with normalized vectors == cosine similarity
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings.astype(np.float32))
        self.documents = documents

    def save(self, path: str | None = None) -> None:
        index_path = Path(path or settings.faiss_index_path)
        index_path.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(index_path / "index.faiss"))
        with open(index_path / "documents.pkl", "wb") as f:
            pickle.dump(self.documents, f)

    def load(self, path: str | None = None) -> None:
        index_path = Path(path or settings.faiss_index_path)

        self.index = faiss.read_index(str(index_path / "index.faiss"))
        with open(index_path / "documents.pkl", "rb") as f:
            self.documents = pickle.load(f)

    @property
    def size(self) -> int:
        return self.index.ntotal if self.index else 0
