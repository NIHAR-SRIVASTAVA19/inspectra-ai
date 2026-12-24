"""LLM service: language only. It receives evidence and writes cited statements as JSON.
It never classifies intent, scores severity or decides what is true."""
from typing import Any, Protocol

from app.services.rate_limit import shared_limiter
from app.services.retry import STANDARD, call_with_retry


class LLMError(RuntimeError):
    pass


class LLMService(Protocol):
    name: str

    def generate_json(self, system: str, user: str) -> str:
        """Return the model's raw JSON text. Raises LLMError if the service is unavailable."""
        ...


class GeminiLLM:
    def __init__(self, api_key: str, model: str, client: Any | None = None,
                 max_rpm: int = 0) -> None:
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set")
        if client is None:
            from google import genai  # noqa: PLC0415

            client = genai.Client(api_key=api_key)
        self._client = client
        self._model = model
        self._limiter = shared_limiter(model, max_rpm)
        self.name = f"gemini:{model}"
        self.last_usage: dict[str, int] | None = None  # tokens of the latest call (tracing)

    def _call(self, system: str, user: str) -> str:
        self._limiter.wait()
        config: Any = {"response_mime_type": "application/json",
                       "system_instruction": system, "temperature": 0.1}
        resp = self._client.models.generate_content(
            model=self._model, contents=user, config=config)
        meta = getattr(resp, "usage_metadata", None)
        if meta is not None:
            self.last_usage = {"input": int(getattr(meta, "prompt_token_count", 0) or 0),
                               "output": int(getattr(meta, "candidates_token_count", 0) or 0)}
        return str(resp.text or "").strip()

    def generate_json(self, system: str, user: str) -> str:
        try:
            return call_with_retry(lambda: self._call(system, user), STANDARD, service="gemini")
        except Exception as exc:
            raise LLMError(f"Gemini request failed: {type(exc).__name__}: {exc}") from exc


class FakeLLM:
    """Scripted replies for tests. An Exception in the script is raised instead of returned."""

    name = "fake-llm"

    def __init__(self, replies: list[str | Exception] | None = None) -> None:
        self._replies = list(replies or [])
        self.calls: list[tuple[str, str]] = []

    def generate_json(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if not self._replies:
            raise LLMError("fake LLM has no more scripted replies")
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply
