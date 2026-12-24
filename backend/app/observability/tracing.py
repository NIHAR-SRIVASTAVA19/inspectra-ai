"""Langfuse tracing for every chat turn, behind a tiny interface.

One trace per turn, one span per workflow step (input, intent, context, route node, generate,
persist), a generation per LLM call (model, token usage, text lengths), and spans for the voice
steps (stt, ser, tts, voice_e2e). Tracing can never break a turn: every call is wrapped, and
with no Langfuse keys configured the no-op tracer is used.

Privacy (TS-6): everything goes through the Redactor; the user's text is redacted and cut to
200 characters; answers, evidence and audio are NEVER sent, only lengths, IDs and statuses."""
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from functools import wraps
from typing import Any, ParamSpec

from app.observability.redaction import Redactor

log = logging.getLogger(__name__)


P = ParamSpec("P")


def _safe(fn: Callable[P, None]) -> Callable[P, None]:
    @wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> None:
        try:
            fn(*args, **kwargs)
        except Exception as exc:  # observability must never affect the user's answer
            log.debug("tracing call %s failed: %s", fn.__name__, exc)

    return wrapper


class TurnTrace:
    """No-op turn trace (used when Langfuse is not configured). Subclassed for Langfuse."""

    trace_id: str = ""

    def __init__(self) -> None:
        self.tokens: dict[str, int] = {}  # totals of the turn; empty when none were reported

    def count(self, usage: dict[str, int] | None) -> None:
        for name, n in (usage or {}).items():
            self.tokens[name] = self.tokens.get(name, 0) + n

    def step(self, name: str, start: datetime, end: datetime,
             metadata: dict[str, Any] | None = None, error: str | None = None) -> None: ...

    def generation(self, name: str, model: str, start: datetime, end: datetime,
                   input_chars: int, output_chars: int, usage: dict[str, int] | None = None,
                   error: str | None = None) -> None: ...

    def finish(self, output: dict[str, Any], error: str | None = None) -> None: ...


class Tracer:
    """No-op tracer."""

    enabled = False

    def begin(self, trace_id: str, name: str, input_text: str,
              metadata: dict[str, Any]) -> TurnTrace:
        turn = TurnTrace()
        turn.trace_id = trace_id
        return turn

    def late_span(self, trace_id: str, name: str, duration_ms: float) -> None:
        """A step measured after the turn finished (text-to-speech, voice end to end)."""

    def flush(self) -> None: ...


current_turn: ContextVar[TurnTrace | None] = ContextVar("current_turn", default=None)


@contextmanager
def use_turn(turn: TurnTrace) -> Iterator[None]:
    token = current_turn.set(turn)
    try:
        yield
    finally:
        current_turn.reset(token)


def active_turn() -> TurnTrace | None:
    return current_turn.get()


def now() -> datetime:
    return datetime.now(UTC)


# ---- Langfuse implementation ------------------------------------------------------------
class LangfuseTurn(TurnTrace):
    def __init__(self, trace: Any, redactor: Redactor, trace_id: str) -> None:
        super().__init__()
        self._trace, self._red = trace, redactor
        self.trace_id = trace_id

    @_safe
    def step(self, name: str, start: datetime, end: datetime,
             metadata: dict[str, Any] | None = None, error: str | None = None) -> None:
        self._trace.span(name=name, start_time=start, end_time=end,
                         metadata=self._red.payload(metadata or {}),
                         level="ERROR" if error else "DEFAULT",
                         status_message=self._red.text(error) if error else None)

    @_safe
    def generation(self, name: str, model: str, start: datetime, end: datetime,
                   input_chars: int, output_chars: int, usage: dict[str, int] | None = None,
                   error: str | None = None) -> None:
        self._trace.generation(
            name=name, model=model, start_time=start, end_time=end,
            metadata={"input_chars": input_chars, "output_chars": output_chars},
            usage=usage, level="ERROR" if error else "DEFAULT",
            status_message=self._red.text(error) if error else None)

    @_safe
    def finish(self, output: dict[str, Any], error: str | None = None) -> None:
        self._trace.update(output=self._red.payload(output),
                           tags=["error"] if error else None)


class LangfuseTracer(Tracer):
    enabled = True

    def __init__(self, client: Any, redactor: Redactor) -> None:
        self._lf, self._red = client, redactor

    def begin(self, trace_id: str, name: str, input_text: str,
              metadata: dict[str, Any]) -> TurnTrace:
        try:
            trace = self._lf.trace(id=trace_id, name=name,
                                   input={"text": self._red.text(input_text)},
                                   metadata=self._red.payload(metadata))
            return LangfuseTurn(trace, self._red, trace_id)
        except Exception as exc:
            log.debug("could not start trace: %s", exc)
            return super().begin(trace_id, name, input_text, metadata)

    @_safe
    def late_span(self, trace_id: str, name: str, duration_ms: float) -> None:
        end = now()
        self._lf.span(trace_id=trace_id, name=name, start_time=end - timedelta(
            milliseconds=duration_ms), end_time=end)

    @_safe
    def flush(self) -> None:
        self._lf.flush()


def build_tracer(host: str, public_key: str, secret_key: str, names: list[str]) -> Tracer:
    """Langfuse when fully configured, otherwise the no-op tracer."""
    if not (host and public_key and secret_key):
        return Tracer()
    try:
        from langfuse import Langfuse  # noqa: PLC0415

        client = Langfuse(host=host, public_key=public_key, secret_key=secret_key)
        return LangfuseTracer(client, Redactor(names))
    except Exception as exc:
        log.warning("Langfuse unavailable, tracing disabled: %s", exc)
        return Tracer()
