"""Wraps any LLM service so each call becomes a Langfuse generation (model, tokens, lengths).
The prompt and the reply text are not sent, only their sizes."""
from typing import Any

from app.observability.tracing import active_turn, now
from app.services.llm_service import LLMService


class TracedLLM:
    def __init__(self, inner: LLMService) -> None:
        self._inner = inner
        self.name = str(getattr(inner, "name", "llm"))

    def generate_json(self, system: str, user: str) -> str:
        start = now()
        try:
            reply = self._inner.generate_json(system, user)
        except Exception as exc:
            self._record(start, len(system) + len(user), 0, f"{type(exc).__name__}")
            raise
        self._record(start, len(system) + len(user), len(reply), None)
        return reply

    def _record(self, start: Any, in_chars: int, out_chars: int, error: str | None) -> None:
        turn = active_turn()
        if turn is None:
            return
        usage = getattr(self._inner, "last_usage", None)
        turn.count(usage)
        turn.generation("llm_answer", self.name, start, now(),
                        in_chars, out_chars, usage, error)
