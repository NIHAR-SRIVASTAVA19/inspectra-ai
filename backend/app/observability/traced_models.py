"""Records each embedding and vision call as a Langfuse generation (model, sizes, errors).
Inputs and outputs themselves are never sent."""
from collections.abc import Callable
from datetime import datetime
from typing import TypeVar

from app.observability.tracing import active_turn, now
from app.schemas.visual import VisualAnswer
from app.services.embedding_service import EmbeddingService
from app.services.vlm_service import VisionService

T = TypeVar("T")


def _traced(name: str, model: str, input_chars: int, call: Callable[[], T]) -> T:
    start = now()
    try:
        result = call()
    except Exception as exc:
        _record(name, model, start, input_chars, type(exc).__name__)
        raise
    _record(name, model, start, input_chars, None)
    return result


def _record(name: str, model: str, start: datetime, input_chars: int,
            error: str | None) -> None:
    turn = active_turn()
    if turn:
        turn.generation(name, model, start, now(), input_chars, 0, None, error)


class TracedEmbeddings:
    def __init__(self, inner: EmbeddingService) -> None:
        self._inner = inner
        self.name = inner.name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return _traced("embedding", self.name, sum(map(len, texts)),
                       lambda: self._inner.embed_documents(texts))

    def embed_query(self, text: str) -> list[float]:
        return _traced("embedding", self.name, len(text), lambda: self._inner.embed_query(text))


class TracedVision:
    def __init__(self, inner: VisionService) -> None:
        self._inner = inner
        self.name = inner.name

    def caption(self, image_jpeg: bytes) -> str:
        return _traced("vision_caption", self.name, 0, lambda: self._inner.caption(image_jpeg))

    def interpret(self, image_jpeg: bytes, question: str) -> VisualAnswer:
        return _traced("vision_interpret", self.name, len(question),
                       lambda: self._inner.interpret(image_jpeg, question))

    def describe_figure(self, image_png: bytes) -> str:
        return _traced("vision_figure", self.name, 0,
                       lambda: self._inner.describe_figure(image_png))
