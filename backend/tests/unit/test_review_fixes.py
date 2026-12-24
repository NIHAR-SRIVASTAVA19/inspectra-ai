"""Regressions for the strict review of 24/12/2026: finding links, narration, tokens, privacy."""
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from app.observability.redaction import Redactor
from app.observability.traced_llm import TracedLLM
from app.observability.traced_models import TracedVision
from app.observability.tracing import TurnTrace, use_turn
from app.schemas.llm import AnswerResult, AnswerStatement
from app.schemas.provenance import EvidenceItem, EvidenceKind
from app.schemas.visual import FrameInterpretation
from app.services.embedding_service import EmbeddingError, GeminiEmbeddingService
from app.services.finding_links import belongs_to
from app.services.llm_service import GeminiLLM, LLMError
from app.services.vlm_service import GeminiVision
from app.telemetry.sensors import measured_sensors, mentioned_sensors
from app.workflow.nodes_answer import (
    NARRATION_PREFIX,
    OLD_SOURCE_PREFIX,
    _label_narration,
    _missing_frame,
    _only_visible_at,
    _visual_answer,
)
from app.workflow.state import Route

pytestmark = pytest.mark.unit
TELEMETRY = "telemetry_analysis"


@pytest.mark.parametrize("said,kind,label,text,linked", [
    ("Fan 3 makes a grinding noise", TELEMETRY, "telemetry analysis: temperature_exhaust",
     "min 32.5, max 41.9", False),  # the defect: reached a report as support
    ("The intake filter is dusty", TELEMETRY, "telemetry analysis: temperature_inlet", "", False),
    ("Exhaust temperature is too high", TELEMETRY, "telemetry analysis: temperature_exhaust", "",
     True),
    ("Fan 3 is below minimum speed", TELEMETRY, "telemetry analysis: fan_speed", "", True),
    ("Log that as a finding", TELEMETRY, "telemetry analysis: humidity", "", True),
    ("Log that the PDU label is missing", TELEMETRY, "telemetry analysis: humidity", "", False),
    ("A cable covers the exhaust grille", "transcript_chunk", "demo.mp4 transcript @51.0s",
     "At the rear, a cable bundle is covering part of the exhaust grille.", True),
    ("The PDU label is missing", "document_chunk", "Manual, p.3",
     "Release the two thumb screws and slide the fan out.", False),
])
def test_only_evidence_about_the_same_thing_is_linked_to_a_finding(
        said: str, kind: str, label: str, text: str, linked: bool) -> None:
    assert belongs_to(said, said, kind, label, text) is linked


def test_sensor_words_match_whole_words_and_a_named_side_wins() -> None:
    assert mentioned_sensors("Did we download the report?") == []
    assert mentioned_sensors("highest inlet temperature") == ["temperature_inlet"]
    assert mentioned_sensors("temperature_exhaust") == ["temperature_exhaust"]
    assert measured_sensors("the exhaust grille is blocked") == []


def _state(question: str, shows: bool) -> tuple[Any, AnswerResult]:
    frame, video = uuid4(), uuid4()
    spoken = EvidenceItem(key="E1", kind=EvidenceKind.TRANSCRIPT_CHUNK, source_id=uuid4(),
                          label="demo.mp4 transcript @51.0s", text="a cable covers the grille")
    evidence = [spoken]
    if shows:
        evidence.append(EvidenceItem(key="E2", kind=EvidenceKind.VIDEO_FRAME, source_id=frame,
                                     label="video frame @52.0s", text="A cable on the grille.",
                                     timestamp_seconds=52.0))
    state = {"query": question, "route": Route.HISTORY, "evidence": evidence,
             "availability": {"video": True}, "warnings": [],
             "interpretations": [FrameInterpretation(
                 frame_id=frame, video_id=video, timestamp_seconds=52.0, question=question,
                 status="interpreted", description="A rack.", shows_what_was_asked=shows)]}
    result = AnswerResult(status="answered", evidence=evidence, statements=[AnswerStatement(
        text="A cable covers the grille.", evidence_keys=["E2" if shows else "E1"])])
    return state, result


def test_narration_never_answers_a_visual_question_as_if_it_was_seen() -> None:
    # no word in this question marks it as visual, which is how it slipped through
    state, result = _state("Did the walkthrough find a cable blocking the rear grille?", False)
    labelled = _label_narration(state, result)
    assert labelled.statements[0].text.startswith(NARRATION_PREFIX)
    assert _missing_frame(state, labelled) == "no_supporting_frame"


def test_a_frame_that_shows_it_needs_no_narration_label() -> None:
    state, result = _state("Did the walkthrough find a cable blocking the rear grille?", True)
    labelled = _label_narration(state, result)
    assert labelled.statements[0].text == "A cable covers the grille."
    assert _missing_frame(state, labelled) is None


def test_when_questions_say_that_frames_only_prove_visible_at() -> None:
    state, result = _state("When does the cable appear in the video?", True)
    assert _only_visible_at(state, result)
    state, result = _state("Is the cable visible in the video?", True)
    assert not _only_visible_at(state, result)


class _Client:
    """A Gemini client that answers once (with token counts), then fails."""

    def __init__(self, text: str) -> None:
        self.replies: list[Any] = [SimpleNamespace(text=text, usage_metadata=SimpleNamespace(
            prompt_token_count=900, candidates_token_count=80))]
        self.models = self

    def generate_content(self, **_: Any) -> Any:
        if not self.replies:
            raise ValueError("400 INVALID_ARGUMENT")
        return self.replies.pop()


class _Turn(TurnTrace):
    def __init__(self) -> None:
        super().__init__()
        self.usages: list[Any] = []

    def generation(self, *args: Any, **kwargs: Any) -> None:
        self.usages.append(args[6])


def test_a_failed_call_does_not_repeat_the_previous_calls_tokens() -> None:
    llm, turn = TracedLLM(GeminiLLM("k", "m", _Client("{}"))), _Turn()
    with use_turn(turn):
        llm.generate_json("s", "u")
        with pytest.raises(LLMError):
            llm.generate_json("s", "u")
    assert turn.usages == [{"input": 900, "output": 80}, None]
    assert turn.tokens == {"input": 900, "output": 80}


def test_vision_calls_report_their_tokens() -> None:
    reply = '{"description": "a rack", "shows_what_was_asked": false}'
    vlm, turn = TracedVision(GeminiVision("k", "m", _Client(reply))), _Turn()
    with use_turn(turn):
        vlm.interpret(b"jpeg", "smoke?")
    assert turn.usages == [{"input": 900, "output": 80}]


def test_timestamps_are_not_redacted_as_phone_numbers() -> None:
    r = Redactor([])
    assert r.text("fan at 2026-11-18 10:30 was 2234") == "fan at 2026-11-18 10:30 was 2234"
    assert r.text("call +91 98765 43210") == "call [phone]"


@pytest.mark.parametrize("said,labelled", [
    ("A cable bundle partially covered the exhaust grille.", True),
    ("Report IR-2026-0214 found a cable bundle over the grille.", False),
])
def test_an_old_report_is_not_presented_as_this_inspection(said: str, labelled: bool) -> None:
    state, result = _state("Did the walkthrough find a cable blocking the rear grille?", False)
    old = EvidenceItem(key="E1", kind=EvidenceKind.DOCUMENT_CHUNK, source_id=uuid4(),
                       label="IR-2026-0214.pdf, p.1", text="cable bundle over the grille")
    state["evidence"] = [old]
    result = result.model_copy(update={"statements": [
        AnswerStatement(text=said, evidence_keys=["E1"])]})
    text = _visual_answer(state, result).statements[0].text
    assert text == (OLD_SOURCE_PREFIX + said if labelled else said)


def test_a_used_up_daily_limit_is_explained_in_plain_words() -> None:
    class Quota(Exception):
        code = 429

    class Client:
        def __init__(self) -> None:
            self.models = self

        def embed_content(self, **_: Any) -> Any:
            raise Quota("429 RESOURCE_EXHAUSTED {'quotaId': 'EmbedContentRequestsPerDay'}")

    service = GeminiEmbeddingService.__new__(GeminiEmbeddingService)
    service._client, service._model, service._batch = Client(), "m", 1  # type: ignore[assignment]
    with pytest.raises(EmbeddingError, match="free daily limit of m is used up") as e:
        service.embed_query("x")
    assert "RESOURCE_EXHAUSTED" not in str(e.value)
