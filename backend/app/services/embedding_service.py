"""Embedding providers behind one Protocol. The same provider/model must be used for
indexing and querying (a different model gives incomparable vectors)."""
import hashlib
import math
import re
from typing import Any, Protocol

from app.config import Settings
from app.services.retry import DAILY_QUOTA, STANDARD, call_with_retry, classify

BATCH_SIZE = 50


class EmbeddingError(RuntimeError):
    pass


class EmbeddingService(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class GeminiEmbeddingService:
    """Google Gemini embeddings (free tier). Sends synthetic evidence text only."""

    def __init__(self, api_key: str, model: str) -> None:
        if not api_key:
            raise EmbeddingError("GEMINI_API_KEY is not set")
        from google import genai  # noqa: PLC0415 - imported lazily, optional at test time

        self._client = genai.Client(api_key=api_key)
        self._model = model
        self.name = f"gemini:{model}"
        # gemini-embedding-2 is multimodal and merges a list of inputs into ONE embedding,
        # so it must be called once per text. The text-only -001 model supports real batches.
        self._batch = 1 if model.endswith("embedding-2") else BATCH_SIZE

    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        from google.genai import types  # noqa: PLC0415

        out: list[list[float]] = []
        try:
            for i in range(0, len(texts), self._batch):
                batch = list[Any](texts[i:i + self._batch])

                def request(batch: list[Any] = batch) -> Any:
                    return self._client.models.embed_content(
                        model=self._model, contents=batch,
                        config=types.EmbedContentConfig(task_type=task))

                resp = call_with_retry(request, STANDARD, service="gemini")
                out.extend([list(e.values or []) for e in resp.embeddings or []])
        except Exception as exc:
            if classify(exc).reason == DAILY_QUOTA:
                raise EmbeddingError(
                    f"The free daily limit of {self._model} is used up, so this could not be "
                    "indexed or searched. Try again after the limit resets.") from exc
            raise EmbeddingError(f"Gemini embedding failed: {type(exc).__name__}: {exc}") from exc
        if len(out) != len(texts):
            raise EmbeddingError("Embedding count does not match input count")
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT") if texts else []

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class FakeEmbeddingService:
    """Deterministic hashed bag-of-words vectors. Offline/test use only: it captures lexical
    overlap, not meaning, so it must never be used to claim retrieval quality."""

    name = "fake:hashed-bow-256"
    DIM = 256

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.DIM
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)  # noqa: S324 - not security
            v[h % self.DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def build_embedding_service(settings: Settings) -> EmbeddingService:
    if settings.embedding_provider == "fake":
        return FakeEmbeddingService()
    if settings.embedding_provider == "gemini":
        return GeminiEmbeddingService(settings.gemini_api_key, settings.gemini_embed_model)
    raise EmbeddingError(f"Unknown EMBEDDING_PROVIDER '{settings.embedding_provider}'")
