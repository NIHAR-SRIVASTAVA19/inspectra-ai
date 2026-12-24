import pytest

from app.services.inspection_rules import InvalidTransitionError, check_transition

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("cur", "new"),
    [("draft", "in_progress"), ("in_progress", "findings_review"),
     ("findings_review", "completed"), ("draft", "draft")],
)
def test_valid_transitions(cur: str, new: str) -> None:
    check_transition(cur, new)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("cur", "new"),
    [("draft", "completed"), ("draft", "findings_review"), ("in_progress", "draft"),
     ("completed", "in_progress"), ("findings_review", "in_progress")],
)
def test_invalid_transitions(cur: str, new: str) -> None:
    with pytest.raises(InvalidTransitionError):
        check_transition(cur, new)  # type: ignore[arg-type]
