"""Times in questions: read correctly, or reported as unread. Never silently ignored."""
from datetime import UTC, datetime, time

import pytest

from app.telemetry.time_window import Day, parse_window, read_time

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("text,expected", [
    ("after 2:15 pm", (time(14, 15), None)),  # was read as 02:15
    ("after 10:30 pm", (time(22, 30), None)),
    ("between 1:00 pm and 2:00 pm", (time(13), time(14))),  # was ignored
    ("between 1 and 2 pm", (time(13), time(14))),
    ("from 11:30 to 1:15 pm", (time(11, 30), time(13, 15))),
    ("from 10:15am to 10:30am", (time(10, 15), time(10, 30))),
    ("before 12 am", (None, time(0))),
    ("from 12:05 p.m. until 12:10 p.m.", (time(12, 5), time(12, 10))),
])
def test_am_and_pm_are_read(text: str, expected: tuple[time | None, time | None]) -> None:
    assert parse_window(text) == expected


@pytest.mark.parametrize("text,moment", [
    ("What was the exhaust temperature at 10:20?", time(10, 20)),
    ("fan speed around 2:05 pm", time(14, 5)),
    ("how fast was the fan at 9 am", time(9)),
])
def test_a_single_moment_is_read(text: str, moment: time) -> None:
    asked = read_time(text)
    assert asked and asked.moment == moment and not asked.unread


@pytest.mark.parametrize("text", [
    "average fan speed in the last 30 minutes", "power consumption last winter",
    "what was it two hours ago", "readings from yesterday", "fan speed in March",
    "fan speed between 10 and 11", "between 10:30 and 10:15", "after 25:00",
    "the last few minutes of the run",
])
def test_a_time_we_cannot_use_is_reported(text: str) -> None:
    asked = read_time(text)
    assert asked and asked.unread


@pytest.mark.parametrize("text", [
    "What was the highest exhaust temperature and when did it happen?",
    "Did the inlet stay between 20 and 27 degrees?", "Was fan speed between 3000 and 6000 rpm?",
    "Did it drop after 3 readings?", "Have past inspections found this?",
    "Did fan 3 drop below its minimum speed during this inspection?",
    "What did the last inspection say?", "The temperature may have peaked",
])
def test_questions_without_a_time_are_left_alone(text: str) -> None:
    assert read_time(text) is None


@pytest.mark.parametrize("text", ["on 18 November", "on November 18th, 2026", "on 2026-11-18"])
def test_dates_are_read(text: str) -> None:
    asked = read_time(f"fan speed {text} after 10:30")
    assert asked and asked.window == (time(10, 30), None) and asked.day
    found = asked.day.on(datetime(2026, 11, 18, 9, tzinfo=UTC))
    assert found and found.isoformat() == "2026-11-18"


def test_an_impossible_date_matches_nothing() -> None:
    assert Day(2, 31).on(datetime(2026, 11, 18, tzinfo=UTC)) is None
