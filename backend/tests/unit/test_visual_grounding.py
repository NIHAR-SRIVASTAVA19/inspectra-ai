import json
from typing import Any
from uuid import uuid4

import pytest

from app.schemas.visual import (
    FrameCandidate,
    FrameInterpretation,
    VisualAnswer,
    VisualClaim,
)
from app.services.visual_interpretation import interpret_frames
from app.services.vlm_service import FakeVision, GeminiVision, VisionError
from app.workflow.grounding import NO_FRAME_MESSAGE, format_frame_reference, ground_claims

pytestmark = pytest.mark.unit
VIDEO = uuid4()


def _interp(status: str = "interpreted", answers: bool | None = True, ts: float = 24.0):  # type: ignore[no-untyped-def]
    return FrameInterpretation(
        frame_id=uuid4(), video_id=VIDEO, timestamp_seconds=ts, question="q", status=status,
        description="d" if status == "interpreted" else None, shows_what_was_asked=answers)


def test_claim_is_grounded_only_with_interpreted_positive_frame() -> None:
    good = _interp()
    result = ground_claims([VisualClaim(text="Amber LED on tray", frame_ids=[good.frame_id])],
                           [good])
    (c,) = result.claims
    assert c.status == "grounded" and c.frame_id == good.frame_id
    assert c.timestamp_seconds == 24.0 and c.video_id == VIDEO
    assert result.any_grounded and result.message is None
    assert "24.0s" in format_frame_reference(c)


@pytest.mark.parametrize(
    ("interp", "reason"),
    [
        (_interp(answers=False), "does not show"),
        (_interp(status="not_interpreted", answers=None), "could not be interpreted"),
    ],
)
def test_ungrounded_when_frame_not_positive(interp: FrameInterpretation, reason: str) -> None:
    result = ground_claims([VisualClaim(text="x", frame_ids=[interp.frame_id])], [interp])
    assert result.claims[0].status == "ungrounded" and reason in str(result.claims[0].reason)
    assert not result.any_grounded and result.message == NO_FRAME_MESSAGE


def test_transcript_or_caption_mention_never_grounds_a_claim() -> None:
    """A claim backed only by a transcript/caption cites no interpreted frame."""
    result = ground_claims([VisualClaim(text="The LED is amber (narrator said so)")],
                           [_interp()])
    assert result.claims[0].status == "ungrounded"
    assert "cites no frame" in str(result.claims[0].reason)
    # citing a frame id that was never retrieved/interpreted is also ungrounded
    ghost = ground_claims([VisualClaim(text="x", frame_ids=[uuid4()])], [_interp()])
    assert ghost.claims[0].status == "ungrounded"
    assert "not retrieved" in str(ghost.claims[0].reason)


def test_second_cited_frame_can_ground_and_empty_input_is_neutral() -> None:
    bad, good = _interp(answers=False), _interp(ts=30.0)
    r = ground_claims([VisualClaim(text="x", frame_ids=[bad.frame_id, good.frame_id])],
                      [bad, good])
    assert r.claims[0].status == "grounded" and r.claims[0].timestamp_seconds == 30.0
    empty = ground_claims([], [])
    assert not empty.any_grounded and empty.message is None


def _cand(score: float) -> FrameCandidate:
    return FrameCandidate(frame_id=uuid4(), video_id=VIDEO, timestamp_seconds=score * 10,
                          score=score, retrieval_caption="cap", file_name="v.mp4")


def test_interpretation_uses_image_bytes_and_falls_back_when_vlm_fails() -> None:
    seen: list[bytes] = []

    class Spy(FakeVision):
        def interpret(self, image_jpeg: bytes, question: str) -> VisualAnswer:
            seen.append(image_jpeg)
            if len(seen) == 2:
                raise VisionError("quota")
            return VisualAnswer(description="ok", shows_what_was_asked=True)

    cands = [_cand(0.9), _cand(0.8), _cand(0.7), _cand(0.6)]
    out = interpret_frames(cands, "q", Spy(), lambda fid: b"IMG-" + str(fid)[:4].encode(),
                           max_frames=3)
    assert len(out) == 3 and [o.frame_id for o in out] == [c.frame_id for c in cands[:3]]
    assert [o.status for o in out] == ["interpreted", "not_interpreted", "interpreted"]
    assert out[1].description is None and out[1].error == "quota"
    assert all(b.startswith(b"IMG-") for b in seen)  # real image bytes were sent, not captions


class _Resp:
    def __init__(self, text: str) -> None:
        self.text = text


class _Models:
    def __init__(self, replies: list[str]) -> None:
        self.replies, self.calls = replies, 0

    def generate_content(self, **kwargs: Any) -> _Resp:
        self.calls += 1
        return _Resp(self.replies.pop(0))


class _Client:
    def __init__(self, replies: list[str]) -> None:
        self.models = _Models(replies)


def test_gemini_interpretation_validates_json_with_bounded_retry() -> None:
    ok = json.dumps({"description": "amber LED", "shows_what_was_asked": True})
    client = _Client(["not json at all", ok])
    out = GeminiVision("k", "m", client).interpret(b"\xff\xd8", "is it amber?")
    assert out.shows_what_was_asked is True and client.models.calls == 2

    bad = _Client(["nope", json.dumps({"description": "x"})])  # second reply misses a field
    with pytest.raises(VisionError, match="invalid interpretation JSON"):
        GeminiVision("k", "m", bad).interpret(b"\xff\xd8", "q")
    assert bad.models.calls == 2  # bounded
