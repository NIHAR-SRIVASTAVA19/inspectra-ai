import pytest
from frontend import steps

pytestmark = pytest.mark.unit


def _files(*states: str) -> steps.Items:
    return [{"processing_status": s} for s in states]


def _found(*states: str) -> steps.Items:
    return [{"status": s} for s in states]


@pytest.mark.parametrize(("status", "files", "found", "open_steps", "now"), [
    ("draft", (), (), {"5. Metrics"}, None),
    ("in_progress", (), (), {"1. Evidence", "5. Metrics"}, "1. Evidence"),
    ("in_progress", ("processed", "uploaded"), (), {"1. Evidence", "5. Metrics"}, "1. Evidence"),
    ("in_progress", ("processed", "processing"), (), {"1. Evidence", "5. Metrics"}, "1. Evidence"),
    ("in_progress", ("processed", "processed"), ("pending_review",),
     {"1. Evidence", "2. AI Copilot", "5. Metrics"}, "2. AI Copilot"),
    ("findings_review", ("processed",), ("pending_review", "rejected"),
     {"1. Evidence", "2. AI Copilot", "3. Findings", "5. Metrics"}, "3. Findings"),
    ("findings_review", ("processed",), ("confirmed", "pending_review"),
     set(steps.STEPS), "3. Findings"),
    ("findings_review", ("processed",), ("edited", "rejected"), set(steps.STEPS), "4. Report"),
    ("completed", ("processed",), ("confirmed",), set(steps.STEPS), "5. Metrics"),
])
def test_each_step_opens_in_order(status: str, files: tuple[str, ...], found: tuple[str, ...],
                                  open_steps: set[str], now: str | None) -> None:
    state = (status, _files(*files), _found(*found))
    assert set(steps.STEPS) - set(steps.locked(*state)) == open_steps
    assert steps.current(*state) == now


def test_the_reason_says_what_to_wait_for() -> None:
    reasons = steps.locked("in_progress", _files("processing", "uploaded", "processed"), [])
    assert reasons[steps.COPILOT].startswith("2 file(s) are not processed yet")
