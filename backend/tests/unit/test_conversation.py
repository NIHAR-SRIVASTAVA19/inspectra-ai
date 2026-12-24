import pytest

from app.workflow.conversation import ChatMessage, history_lines, is_follow_up, resolve_query

pytestmark = pytest.mark.unit

ASKED = "Did fan 3 drop below its minimum speed?"
HISTORY = [ChatMessage(role="user", content=ASKED),
           ChatMessage(role="assistant", content="It fell to 2234 rpm. [E1]")]


@pytest.mark.parametrize("text", [
    "When did that start?", "What was done about it?", "How long does it take?",
    "What about between 10:15 and 10:30?", "And the exhaust temperature?",
])
def test_follow_ups_are_completed_with_the_question_they_refer_to(text: str) -> None:
    assert is_follow_up(text)
    assert resolve_query(text, HISTORY) == f"{ASKED} {text}"


@pytest.mark.parametrize("text", [
    "How do I replace a failed fan tray?", "What is the model number of this rack?",
    "What was the highest exhaust temperature?", "Is the fan that failed still in the rack?",
])
def test_self_contained_questions_are_left_alone(text: str) -> None:
    assert not is_follow_up(text) and resolve_query(text, HISTORY) == text


def test_chain_of_follow_ups_reaches_back_to_the_real_question() -> None:
    history = [*HISTORY, ChatMessage(role="user", content="When did that start?")]
    assert resolve_query("Did it recover?", history) == f"{ASKED} Did it recover?"


def test_follow_up_without_history_stays_as_typed() -> None:
    assert resolve_query("What about it?", []) == "What about it?"


def test_history_lines_drop_old_citation_keys() -> None:
    assert history_lines(HISTORY)[1] == "Assistant: It fell to 2234 rpm."
