from datetime import timedelta
from typing import Any

import pytest

from app.observability.redaction import Redactor
from app.observability.traced_llm import TracedLLM
from app.observability.traced_models import TracedEmbeddings, TracedVision
from app.observability.tracing import LangfuseTracer, Tracer, now, use_turn
from app.services.embedding_service import FakeEmbeddingService
from app.services.llm_service import FakeLLM, LLMError
from app.services.vlm_service import FakeVision, VisionError

pytestmark = pytest.mark.unit


class StubLangfuse:
    """Records exactly what would be sent to Langfuse."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def trace(self, **kw: Any) -> "StubLangfuse":
        self.calls.append(("trace", kw))
        return self

    def span(self, **kw: Any) -> None:
        self.calls.append(("span", kw))

    def generation(self, **kw: Any) -> None:
        self.calls.append(("generation", kw))

    def update(self, **kw: Any) -> None:
        self.calls.append(("update", kw))

    def flush(self) -> None:
        self.calls.append(("flush", {}))


def test_redactor_removes_emails_phones_and_the_inspectors_name() -> None:
    r = Redactor(["Nihar Srivastava"])
    out = r.text("Nihar Srivastava (nihar@example.com, +91 98765 43210) says srivastava is here")
    assert "nihar" not in out.lower() and "srivastava" not in out.lower()
    assert "@" not in out and "98765" not in out
    assert out.count("[name]") == 2 and "[email]" in out and "[phone]" in out


def test_redactor_leaves_technical_text_alone_and_truncates() -> None:
    r = Redactor(["Nihar"])
    assert r.text("Fan 3 RPM 2400 at 10:22:00 on ASSET-012") == (
        "Fan 3 RPM 2400 at 10:22:00 on ASSET-012")
    assert len(r.text("x" * 500)) == 201
    assert Redactor([]).text("hello") == "hello"
    assert r.payload({"a": ["Nihar", 3, {"b": "mail me@x.io"}]}) == {
        "a": ["[name]", 3, {"b": "mail [email]"}]}


def test_langfuse_tracer_redacts_everything_it_sends() -> None:
    lf = StubLangfuse()
    tracer = LangfuseTracer(lf, Redactor(["Nihar Srivastava"]))
    turn = tracer.begin("t1", "chat_turn", "Nihar Srivastava asks: mail nihar@x.com the model?",
                        {"inspector": "Nihar Srivastava"})
    t0 = now()
    turn.step("intent", t0, t0 + timedelta(milliseconds=5), {"note": "by Nihar"},
              error="failed for nihar@x.com")
    turn.generation("llm_answer", "gemini:x", t0, now(), 100, 50, {"input": 10, "output": 5})
    turn.finish({"answer_status": "answered", "who": "Nihar"})
    tracer.late_span("t1", "tts", 120.0)
    blob = repr(lf.calls).lower()
    assert "nihar" not in blob and "srivastava" not in blob and "@x.com" not in blob
    kinds = [k for k, _ in lf.calls]
    assert kinds == ["trace", "span", "generation", "update", "span"]
    span = lf.calls[1][1]
    assert span["level"] == "ERROR" and span["name"] == "intent"
    assert lf.calls[2][1]["usage"] == {"input": 10, "output": 5}


def test_tracing_failures_never_reach_the_caller() -> None:
    class Broken(StubLangfuse):
        def span(self, **kw: Any) -> None:
            raise RuntimeError("langfuse down")

        def trace(self, **kw: Any) -> "StubLangfuse":
            return self

    turn = LangfuseTracer(Broken(), Redactor([])).begin("t", "n", "hi", {})
    turn.step("x", now(), now())  # must not raise
    turn.finish({})
    assert Tracer().begin("t", "n", "hi", {}).trace_id == "t"  # no-op tracer works


def test_traced_llm_records_a_generation_with_sizes_not_text() -> None:
    lf = StubLangfuse()
    turn = LangfuseTracer(lf, Redactor([])).begin("t", "chat_turn", "q", {})
    inner = FakeLLM(['{"statements": []}', LLMError("boom")])
    inner.last_usage = {"input": 7, "output": 3}  # type: ignore[attr-defined]
    llm = TracedLLM(inner)
    with use_turn(turn):
        llm.generate_json("SYSTEM SECRET PROMPT", "user text")
        with pytest.raises(LLMError):
            llm.generate_json("s", "u")
    gens = [kw for k, kw in lf.calls if k == "generation"]
    assert gens[0]["usage"] == {"input": 7, "output": 3}
    assert gens[0]["metadata"] == {"input_chars": 29, "output_chars": 18}
    assert "SECRET" not in repr(lf.calls) and gens[1]["level"] == "ERROR"
    # outside a traced turn nothing is recorded and nothing breaks
    before = len(lf.calls)
    TracedLLM(FakeLLM(["{}"])).generate_json("s", "u")
    assert len(lf.calls) == before


def test_embedding_and_vision_calls_are_recorded_without_their_content() -> None:
    lf = StubLangfuse()
    turn = LangfuseTracer(lf, Redactor([])).begin("t", "chat_turn", "q", {})
    with use_turn(turn):
        TracedEmbeddings(FakeEmbeddingService()).embed_query("SECRET query")
        with pytest.raises(VisionError):
            TracedVision(FakeVision(fail=True)).interpret(b"SECRET", "amber?")
    gens = [kw for k, kw in lf.calls if k == "generation"]
    assert [g["name"] for g in gens] == ["embedding", "vision_interpret"]
    assert gens[1]["level"] == "ERROR" and "SECRET" not in repr(gens)
