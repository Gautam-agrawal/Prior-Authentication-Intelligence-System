from contextlib import asynccontextmanager
from fastapi import FastAPI
from .routes import router, init_pipeline
from ..rag.retriever import ClinicalRetriever
from ..models.gemma_client import GemmaClient
from config.settings import get_settings

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    retriever = ClinicalRetriever()
    retriever.load_index()

    gemma = GemmaClient()
    init_pipeline(retriever, gemma)

    yield

    gemma.close()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
)

app.include_router(router, prefix="/api/v1")
