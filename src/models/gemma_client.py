import httpx
from config.settings import get_settings

settings = get_settings()

PRIOR_AUTH_LABELS = ["approved", "denied", "needs_more_info"]


class GemmaClient:
    def __init__(self, model: str | None = None, base_url: str | None = None):
        self.model = model or settings.gemma_model
        self.base_url = base_url or settings.ollama_base_url
        self._client = httpx.Client(timeout=120.0)

    def generate(self, prompt: str, temperature: float = 0.1) -> str:
        response = self._client.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "temperature": temperature,
                "stream": False,
            },
        )
        response.raise_for_status()
        return response.json()["response"].strip()

    def classify(self, prompt: str) -> dict:
        raw = self.generate(prompt, temperature=0.0)

        label = "needs_more_info"
        for candidate in PRIOR_AUTH_LABELS:
            if candidate in raw.lower():
                label = candidate
                break

        return {"label": label, "raw_response": raw}

    def close(self) -> None:
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
