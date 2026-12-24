import json
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest

from app.retrieval.text_retriever import RetrievedChunk
from app.schemas.provenance import EvidenceItem, EvidenceKind, Provenance
from app.schemas.telemetry import AnalysisResultOut
from app.schemas.visual import FrameInterpretation
from app.services.answer_service import (
    INVALID_MESSAGE,
    NO_EVIDENCE_MESSAGE,
    UNAVAILABLE_MESSAGE,
    generate_answer,
)
from app.services.evidence_context import build_evidence, telemetry_text
from app.services.llm_service import FakeLLM, GeminiLLM, LLMError

pytestmark = pytest.mark.unit


def _ev(key: str, text: str, kind: EvidenceKind = EvidenceKind.DOCUMENT_CHUNK) -> EvidenceItem:
    return EvidenceItem(key=key, kind=kind, source_id=uuid4(), label="Manual, p.2", text=text)


EVIDENCE = [_ev("E1", "Minimum permitted fan speed is 3000 rpm."),
            _ev("E2", "fan_speed_rpm min 2400, max 6150; 87 readings exceeded it",
                EvidenceKind.TELEMETRY_ANALYSIS)]


def _reply(*statements: dict[str, Any], insufficient: bool = False) -> str:
    return json.dumps({"statements": list(statements), "insufficient_evidence": insufficient})


def test_no_evidence_refuses_without_calling_the_llm() -> None:
    llm = FakeLLM()
    r = generate_answer(llm, "what is the fan limit?", [])
    assert r.status == "insufficient_evidence" and r.message == NO_EVIDENCE_MESSAGE
    assert llm.calls == []


def test_valid_answer_is_labelled_llm_interpretation_with_citations() -> None:
    llm = FakeLLM([_reply({"text": "The minimum fan speed is 3000 rpm.",
                           "evidence_keys": ["E1"]})])
    r = generate_answer(llm, "fan limit?", EVIDENCE, tone_hint="frustrated")
    assert r.status == "answered" and r.attempts == 1
    assert r.statements[0].provenance == Provenance.LLM_INTERPRETATION
    assert r.statements[0].evidence_keys == ["E1"]
    system, user = llm.calls[0]
    assert "ONLY the numbered evidence" in system
    assert "[E1] (document_chunk; Manual, p.2)" in user and "frustrated" in user


def test_llm_cannot_claim_human_confirmed_or_observed_provenance() -> None:
    llm = FakeLLM([_reply({"text": "Fan limit is 3000 rpm.", "evidence_keys": ["E1"],
                           "provenance": "human_confirmed"})])
    r = generate_answer(llm, "q", EVIDENCE)
    assert r.statements[0].provenance == Provenance.LLM_INTERPRETATION


@pytest.mark.parametrize("statement", [
    {"text": "The fan is probably failing.", "evidence_keys": []},  # uncited
    {"text": "Limit is 3000 rpm.", "evidence_keys": ["E9"]},  # cites unknown evidence
    {"text": "Limit is 3000 rpm.", "evidence_keys": ["E1", "E9"]},  # partly unknown
    {"text": "The limit is 3500 rpm.", "evidence_keys": ["E1"]},  # number not in evidence
])
def test_invalid_statements_are_dropped_and_never_returned(statement: dict[str, Any]) -> None:
    llm = FakeLLM([_reply(statement)] * 3)
    r = generate_answer(llm, "q", EVIDENCE)
    assert r.status == "invalid_output" and r.statements == []
    assert r.message == INVALID_MESSAGE and r.evidence == EVIDENCE  # raw evidence still shown
    assert r.attempts == 3 and r.dropped_statements == 3


def test_good_statements_survive_when_a_bad_one_is_dropped() -> None:
    llm = FakeLLM([_reply({"text": "Limit is 3000 rpm.", "evidence_keys": ["E1"]},
                          {"text": "Peak was 9999 rpm.", "evidence_keys": ["E2"]})])
    r = generate_answer(llm, "q", EVIDENCE)
    assert r.status == "answered" and len(r.statements) == 1 and r.dropped_statements == 1


def test_number_formats_match_evidence() -> None:
    ev = [_ev("E1", "Exhaust temperature reached 41.50 C (limit 38).")]
    ok = FakeLLM([_reply({"text": "It reached 41.5 C against a limit of 38.",
                          "evidence_keys": ["E1"]})])
    assert generate_answer(ok, "q", ev).status == "answered"


def test_invalid_json_retries_then_recovers_or_falls_back() -> None:
    good = _reply({"text": "Limit is 3000 rpm.", "evidence_keys": ["E1"]})
    r = generate_answer(FakeLLM(["not json", '{"statements": "oops"}', good]), "q", EVIDENCE)
    assert r.status == "answered" and r.attempts == 3
    bad = generate_answer(FakeLLM(["nope", "nope", "nope"]), "q", EVIDENCE)
    assert bad.status == "invalid_output" and bad.statements == [] and bad.attempts == 3


def test_llm_declares_insufficient_evidence() -> None:
    r = generate_answer(FakeLLM([_reply(insufficient=True)]), "unrelated?", EVIDENCE)
    assert r.status == "insufficient_evidence" and r.message == NO_EVIDENCE_MESSAGE


def test_llm_outage_returns_evidence_with_message() -> None:
    r = generate_answer(FakeLLM([LLMError("quota")]), "q", EVIDENCE)
    assert r.status == "llm_unavailable" and r.message == UNAVAILABLE_MESSAGE
    assert r.evidence == EVIDENCE and r.statements == []


def test_evidence_builders_are_deterministic_and_frame_rule_holds() -> None:
    chunk = RetrievedChunk(chunk_id=uuid4(), evidence_id=uuid4(), score=0.9,
                           text="Fan failure procedure", source_type="document_chunk",
                           file_name="manual.pdf", document_role="manual", page_number=2,
                           section="3. Fan failure")
    tr = RetrievedChunk(chunk_id=uuid4(), evidence_id=uuid4(), score=0.8, text="grinding",
                        source_type="transcript_chunk", file_name="v.mp4", document_role="",
                        start_time=16.2, end_time=20.0)
    a = AnalysisResultOut(
        id=uuid4(), inspection_id=uuid4(), evidence_id=uuid4(), sensor_name="fan_speed_rpm",
        window_start=datetime(2026, 1, 1, 10, 0, tzinfo=UTC),
        window_end=datetime(2026, 1, 1, 12, 0, tzinfo=UTC), min_value=2400.0,
        max_value=6150.0, mean_value=4100.5, threshold_value=3000.0, exceedance_count=87,
        analysis_data={"unit": "rpm", "exceedances": [
            {"timestamp": "2026-01-01T10:20:00Z", "value": 2950.0, "source_row_number": 83}]},
        created_at=datetime(2026, 1, 1, tzinfo=UTC))

    def frame(status: str, shows: bool | None) -> FrameInterpretation:
        return FrameInterpretation(
            frame_id=uuid4(), video_id=uuid4(), timestamp_seconds=24.0, question="q",
            status=status, description="amber LED" if status == "interpreted" else None,
            shows_what_was_asked=shows)  # type: ignore[arg-type]

    items = build_evidence([chunk, tr], [a], [frame("interpreted", True),
                                              frame("interpreted", False),
                                              frame("not_interpreted", None)])
    assert [i.key for i in items] == ["E1", "E2", "E3", "E4"]  # only 1 of 3 frames qualifies
    assert [i.kind for i in items] == [
        EvidenceKind.DOCUMENT_CHUNK, EvidenceKind.TRANSCRIPT_CHUNK,
        EvidenceKind.TELEMETRY_ANALYSIS, EvidenceKind.VIDEO_FRAME]
    assert items[0].label == "manual.pdf, p.2, 3. Fan failure"
    assert items[1].timestamp_seconds == 16.2 and items[3].timestamp_seconds == 24.0
    text = telemetry_text(a)
    for number in ("2400", "6150", "4100.5", "3000", "87", "2950", "83"):
        assert number in text


def test_gemini_llm_uses_json_mode_and_reports_failure() -> None:
    seen: dict[str, Any] = {}

    class Models:
        def generate_content(self, **kw: Any) -> Any:
            seen.update(kw)
            raise RuntimeError("400 INVALID_ARGUMENT")

    class Client:
        models = Models()

    llm = GeminiLLM("k", "m", Client())
    with pytest.raises(LLMError, match="INVALID_ARGUMENT"):
        llm.generate_json("sys", "user")
    assert seen["config"]["response_mime_type"] == "application/json"
    assert seen["config"]["system_instruction"] == "sys"
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiLLM("", "m")
