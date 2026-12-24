"""Live test: calls the real Gemini embedding API (free tier). Run with: pytest -m live"""
import pytest

from app.config import get_settings
from app.services.embedding_service import GeminiEmbeddingService

pytestmark = pytest.mark.live


def test_gemini_embeddings_rank_related_text_higher() -> None:
    s = get_settings()
    if not s.gemini_api_key:
        pytest.skip("GEMINI_API_KEY not set")
    emb = GeminiEmbeddingService(s.gemini_api_key, s.gemini_embed_model)
    docs = emb.embed_documents(["The minimum permitted fan speed is 3000 rpm.",
                                "Relative humidity must stay between 20 and 80 percent."])
    q = emb.embed_query("how slow may the fans run?")
    sims = [sum(a * b for a, b in zip(q, d, strict=True)) for d in docs]
    assert sims[0] > sims[1]
