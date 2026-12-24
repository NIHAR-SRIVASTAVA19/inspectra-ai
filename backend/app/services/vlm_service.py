"""Vision-language model providers. Captions are for RETRIEVAL ONLY: they are never proof of
a visual condition (see retrieval/grounding rules). Interpretation is added in M7."""
import json
from typing import Any, Protocol

import cv2
import numpy as np
from pydantic import ValidationError

from app.schemas.visual import VisualAnswer
from app.services.rate_limit import shared_limiter
from app.services.retry import STANDARD, call_with_retry
from app.services.token_usage import TokenUsage

CAPTION_PROMPT = (
    "You describe one still frame from a data-centre equipment inspection video, for a search "
    "index. In one or two factual sentences, list the equipment visible, any status LED colours, "
    "any readable text or numbers, and any obvious physical conditions (cables, dust, damage). "
    "Do not speculate about causes. If something is unclear, say it is unclear."
)


FIGURE_PROMPT = (
    "This is one figure cut out of a technical PDF (a chart, graph, diagram or photo). Describe "
    "it for a search index in at most 120 words: the kind of figure, what it shows, axis names "
    "and units, the data series, and the trend. Quote numbers only if you can read them clearly "
    "in the image. Do not invent values, do not guess causes, and say so if something is "
    "unreadable."
)

INTERPRET_PROMPT = (
    "You are looking at ONE still frame from a data-centre equipment inspection video. "
    "The user asked: {question}\n"
    "Treat the question as a search for what THIS frame shows. Use ONLY what is visible in "
    "this image: no outside knowledge, no guessing, no assumptions about things not shown. "
    'Reply with JSON: {{"description": "<what is visible that is relevant, including any '
    'readable text or numbers>", "shows_what_was_asked": <true ONLY if the thing the question '
    "asks about is actually present and visible in this frame. For a yes/no question this is "
    "true only when the answer is YES. If the thing is absent, not visible or unclear, "
    "false>}}"
)
INTERPRET_ATTEMPTS = 2


class VisionError(RuntimeError):
    pass


class VisionService(Protocol):
    name: str

    def caption(self, image_jpeg: bytes) -> str: ...

    def interpret(self, image_jpeg: bytes, question: str) -> VisualAnswer: ...

    def describe_figure(self, image_png: bytes) -> str: ...


class GeminiVision:
    """Gemini Flash with image input (free tier). Synthetic frames only."""

    def __init__(self, api_key: str, model: str, client: Any | None = None,
                 max_rpm: int = 0) -> None:
        if not api_key:
            raise VisionError("GEMINI_API_KEY is not set")
        if client is None:
            from google import genai  # noqa: PLC0415

            client = genai.Client(api_key=api_key)
        self._client = client
        self._model = model
        self._limiter = shared_limiter(model, max_rpm)
        self.name = f"gemini:{model}"
        self._usage = TokenUsage()

    @property
    def last_usage(self) -> dict[str, int] | None:
        """Tokens of the latest call made by this thread (tracing)."""
        return self._usage.value

    def _generate(self, parts: list[Any], json_mode: bool = False) -> str:
        self._limiter.wait()
        config: Any = {"response_mime_type": "application/json"} if json_mode else None
        resp = self._client.models.generate_content(model=self._model, contents=parts,
                                                    config=config)
        self._usage.add(resp)
        return str(resp.text or "").strip()

    def interpret(self, image_jpeg: bytes, question: str) -> VisualAnswer:
        """Look at the real image and answer the question from it (structured JSON)."""
        from google.genai import types  # noqa: PLC0415

        parts: list[Any] = [types.Part.from_bytes(data=image_jpeg, mime_type="image/jpeg"),
                            INTERPRET_PROMPT.format(question=question)]
        last = ""
        self._usage.reset()
        for _ in range(INTERPRET_ATTEMPTS):
            try:
                raw = call_with_retry(lambda: self._generate(parts, True), STANDARD,
                                      service="gemini")
            except Exception as exc:
                raise VisionError(
                    f"Gemini interpretation failed: {type(exc).__name__}: {exc}") from exc
            try:
                return VisualAnswer.model_validate(json.loads(raw))
            except (ValueError, ValidationError) as exc:
                last = f"{type(exc).__name__}: {raw[:120]}"
        raise VisionError(f"Gemini returned invalid interpretation JSON ({last})")

    def describe_figure(self, image_png: bytes) -> str:
        from google.genai import types  # noqa: PLC0415

        parts: list[Any] = [types.Part.from_bytes(data=image_png, mime_type="image/png"),
                            FIGURE_PROMPT]
        self._usage.reset()
        try:
            text = call_with_retry(lambda: self._generate(parts), STANDARD, service="gemini")
        except Exception as exc:
            raise VisionError(f"Gemini figure description failed: {type(exc).__name__}: "
                              f"{exc}") from exc
        if not text:
            raise VisionError("Gemini returned an empty figure description")
        return text

    def caption(self, image_jpeg: bytes) -> str:
        from google.genai import types  # noqa: PLC0415

        parts: list[Any] = [types.Part.from_bytes(data=image_jpeg, mime_type="image/jpeg"),
                            CAPTION_PROMPT]
        self._usage.reset()
        try:
            text = call_with_retry(lambda: self._generate(parts), STANDARD, service="gemini")
        except Exception as exc:
            raise VisionError(f"Gemini caption failed: {type(exc).__name__}: {exc}") from exc
        if not text:
            raise VisionError("Gemini returned an empty caption")
        return text


class FakeVision:
    """Deterministic pixel-based captions for tests: mentions an amber LED only if amber
    pixels are really present in the image. Offline/test use only."""

    name = "fake:pixel-caption"
    AMBER = np.array([0, 160, 255])  # BGR of (255, 160, 0)

    def __init__(self, fail: bool = False) -> None:
        self._fail = fail

    def caption(self, image_jpeg: bytes) -> str:
        if self._fail:
            raise VisionError("fake vision failure")
        img = cv2.imdecode(np.frombuffer(image_jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise VisionError("fake vision: undecodable image")
        amber = int((np.abs(img.astype(int) - self.AMBER).sum(axis=2) < 60).sum())
        if amber > 400:
            return "Equipment panel with an amber status LED visible."
        return "Equipment panel with green status LEDs; no amber LED visible."

    def describe_figure(self, image_png: bytes) -> str:
        if self._fail:
            raise VisionError("fake vision failure")
        img = cv2.imdecode(np.frombuffer(image_png, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise VisionError("fake vision: undecodable image")
        return f"A figure of {img.shape[1]} by {img.shape[0]} pixels (fake description)."

    def interpret(self, image_jpeg: bytes, question: str) -> VisualAnswer:
        """Pixel-based: answers 'amber' questions truthfully from the image; 'red' never."""
        if self._fail:
            raise VisionError("fake vision failure")
        description = self.caption(image_jpeg)
        q = question.lower()
        if "amber" in q:
            answers = "an amber status led visible" in description.lower()
        elif "red" in q or "smoke" in q:
            answers = False
        else:
            answers = True
        return VisualAnswer(description=description, shows_what_was_asked=answers)
