from uuid import uuid4

import pytest

from app.config import Settings
from app.retrieval.text_retriever import build_filter
from app.services.embedding_service import (
    EmbeddingError,
    FakeEmbeddingService,
    GeminiEmbeddingService,
    build_embedding_service,
)

pytestmark = pytest.mark.unit


def _cos(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_fake_embeddings_are_deterministic_normalised_and_overlap_sensitive() -> None:
    e = FakeEmbeddingService()
    v = e.embed_query("fan speed minimum")
    assert v == e.embed_query("fan speed minimum")
    assert abs(_cos(v, v) - 1.0) < 1e-9
    near = _cos(v, e.embed_documents(["minimum fan speed is 3000"])[0])
    far = _cos(v, e.embed_documents(["humidity range of the hall"])[0])
    assert near > far


def test_provider_selection_and_missing_key() -> None:
    assert isinstance(build_embedding_service(Settings(embedding_provider="fake")),
                      FakeEmbeddingService)
    with pytest.raises(EmbeddingError, match="GEMINI_API_KEY"):
        GeminiEmbeddingService("", "m")
    with pytest.raises(EmbeddingError, match="Unknown"):
        build_embedding_service(Settings(embedding_provider="nope"))


def test_filter_building() -> None:
    iid = uuid4()
    assert build_filter(None, None, None) == {"source_type": "document_chunk"}
    f = build_filter(iid, None, ["manual"])
    assert {"inspection_id": str(iid)} in f["$and"]
    assert {"document_role": {"$in": ["manual"]}} in f["$and"]
