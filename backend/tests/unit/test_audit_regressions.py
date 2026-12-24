"""Regressions for defects found with real models: each test names the failure it prevents."""
import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from app.schemas.llm import AnswerResult, AnswerStatement
from app.schemas.provenance import EvidenceItem, EvidenceKind
from app.services.answer_service import generate_answer
from app.services.llm_service import FakeLLM
from app.services.stt_service import TranscriptSegment
from app.services.video import within_duration
from app.telemetry.analysis import analyze_sensor
from app.telemetry.parser import ReadingRecord
from app.workflow.nodes_answer import (
    NARRATION_PREFIX,
    PAST_REPORT_PREFIX,
    _visual_answer,
)
from app.workflow.routing import is_question_not_command, route_for_question
from app.workflow.state import Route

pytestmark = pytest.mark.unit


def _item(key: str, kind: EvidenceKind, text: str, at: float | None = None) -> EvidenceItem:
    return EvidenceItem(key=key, kind=kind, source_id=uuid4(), label=key, text=text,
                        timestamp_seconds=at)


def test_speech_past_the_end_of_the_video_is_dropped() -> None:
    kept = within_duration([TranscriptSegment(start=51, end=66, text="Real words."),
                            TranscriptSegment(start=60, end=89.98, text="Thank you.")], 65.0)
    assert [(s.text, s.end) for s in kept] == [("Real words.", 65.0)]


@pytest.mark.parametrize("claim", [
    "Nothing in the provided evidence describes a similar fan problem in past inspections.",
    "The provided reports do not mention any fan fault.",
    "No similar problem is described in the evidence.",
])
def test_a_cited_claim_that_the_evidence_lacks_something_is_never_an_answer(claim: str) -> None:
    reply = json.dumps({"statements": [{"text": claim, "evidence_keys": ["E1"]}]})
    llm = FakeLLM([reply, reply, reply])
    r = generate_answer(llm, "similar fan problem before?",
                        [_item("E1", EvidenceKind.DOCUMENT_CHUNK, "Fan 3 bearing wear.")])
    assert r.status != "answered" and not r.statements


def test_a_real_negative_finding_in_a_report_is_still_answerable() -> None:
    reply = json.dumps({"statements": [{"text": "The report found no bearing wear.",
                                        "evidence_keys": ["E1"]}]})
    r = generate_answer(FakeLLM([reply]), "any wear?",
                        [_item("E1", EvidenceKind.DOCUMENT_CHUNK, "No bearing wear was found.")])
    assert r.status == "answered"


def test_confirmed_frames_lead_the_answer_and_narration_is_not_proof() -> None:
    evidence = [_item("E1", EvidenceKind.TRANSCRIPT_CHUNK, "the LED turns amber", 16.0),
                _item("E2", EvidenceKind.VIDEO_FRAME, "An amber LED is lit.", 26.0),
                _item("E3", EvidenceKind.VIDEO_FRAME, "An amber LED is lit.", 20.0)]
    spoken = AnswerStatement(text="The LED turns amber.", evidence_keys=["E1"])
    out = _visual_answer(
        {"query": "When does the amber LED appear in the video?", "route": Route.HISTORY,
         "evidence": evidence},
        AnswerResult(status="answered", statements=[spoken], evidence=evidence))
    assert out.statements[0].evidence_keys == ["E3", "E2"]  # earliest frame first
    assert "20.0s, 26.0s" in out.statements[0].text
    assert out.statements[1].text.startswith(NARRATION_PREFIX)


@pytest.mark.parametrize(("text", "route"), [
    ("Is the amber LED on?", Route.HISTORY),
    ("Is fan 3 broken?", Route.TELEMETRY),
])
def test_questions_are_answered_not_recorded(text: str, route: Route) -> None:
    assert is_question_not_command(text)
    assert route_for_question(text) == route


@pytest.mark.parametrize("text", [
    "Record a finding: fan 3 is grinding.", "Can you log that fan 3 is noisy?",
    "Fan 3 is grinding.", "Is that dust? Please note it.",
])
def test_instructions_and_statements_can_still_be_recorded(text: str) -> None:
    assert not is_question_not_command(text)


def test_analysis_reports_when_the_extremes_happened() -> None:
    start = datetime(2026, 11, 18, 10, 0, tzinfo=UTC)
    rows = [ReadingRecord(timestamp=start + timedelta(minutes=i), sensor_name="temperature_exhaust",
                          value=v, unit="C", source_row_number=i + 1, is_valid=True,
                          validation_message=None)
            for i, v in enumerate([33.0, 41.9, 30.0, 41.9])]
    a = analyze_sensor("temperature_exhaust", rows, None)
    assert a is not None
    assert a.max_at == start + timedelta(minutes=1) and a.min_at == start + timedelta(minutes=2)


def test_a_past_report_is_never_presented_as_what_the_video_shows_now() -> None:
    evidence = [_item("E1", EvidenceKind.DOCUMENT_CHUNK, "The LED was amber in July.")]
    said = AnswerStatement(text="The LED was amber.", evidence_keys=["E1"])
    out = _visual_answer(
        {"query": "Is the amber LED on?", "route": Route.HISTORY, "evidence": evidence},
        AnswerResult(status="answered", statements=[said], evidence=evidence))
    assert out.statements[0].text.startswith(PAST_REPORT_PREFIX)
