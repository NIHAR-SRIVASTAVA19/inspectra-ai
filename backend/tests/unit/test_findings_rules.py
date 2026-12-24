import json

import pytest

from app.services.finding_capture import draft_finding
from app.services.findings import FindingStateError, next_status
from app.services.llm_service import FakeLLM, LLMError

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(("action", "expected"), [
    ("confirm", "confirmed"), ("edit", "edited"), ("reject", "rejected")])
def test_pending_finding_can_be_reviewed(action: str, expected: str) -> None:
    assert next_status("pending_review", action) == expected  # type: ignore[arg-type]


@pytest.mark.parametrize("status", ["confirmed", "edited", "rejected"])
def test_reviewed_finding_is_final(status: str) -> None:
    with pytest.raises(FindingStateError):
        next_status(status, "confirm")


TEXT = "Fan 3 is grinding and runs at about 2400 rpm"


def _reply(title: str, description: str) -> str:
    return json.dumps({"title": title, "description": description})


def test_llm_rewrite_is_accepted_when_it_adds_no_numbers() -> None:
    d = draft_finding(FakeLLM([_reply("Fan 3 grinding", "Fan 3 grinds at about 2400 rpm.")]),
                      TEXT)
    assert (d.generated_by, d.provenance) == ("ai", "llm_interpretation")
    assert d.title == "Fan 3 grinding"


def test_invented_number_falls_back_to_the_inspectors_own_words() -> None:
    d = draft_finding(FakeLLM([_reply("Fan 3", "Fan 3 runs at 1800 rpm.")] * 2), TEXT)
    assert (d.generated_by, d.provenance) == ("inspector", "observed")
    assert d.description == TEXT


@pytest.mark.parametrize("replies", [["not json", "{}"], [LLMError("down")]])
def test_bad_or_missing_llm_falls_back_verbatim(replies: list[object]) -> None:
    d = draft_finding(FakeLLM(replies), TEXT)  # type: ignore[arg-type]
    assert d.generated_by == "inspector" and d.description == TEXT


def test_long_text_gets_a_short_title() -> None:
    d = draft_finding(FakeLLM([LLMError("down")]), "word " * 60)
    assert len(d.title) <= 80 and d.title.endswith("...")
