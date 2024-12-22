from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    app_name: str = "Prior Authorization Intelligence System"
    app_version: str = "1.0.0"

    gemma_model: str = "gemma2:2b"
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    faiss_index_path: str = "data/faiss_index"
    faiss_top_k: int = 5

    mtsamples_path: str = "data/mtsamples.csv"

    host: str = "0.0.0.0"
    port: int = 8000

    class Config:
        env_file = ".env"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
