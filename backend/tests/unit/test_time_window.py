from datetime import UTC, datetime, time

import pytest

from app.telemetry.time_window import on_day, parse_window

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("text,expected", [
    ("between 10:15 and 10:30", (time(10, 15), time(10, 30))),
    ("fan speed from 9:00 to 9:45?", (time(9), time(9, 45))),
    ("what happened after 10:30", (time(10, 30), None)),
    ("readings before 10:15", (None, time(10, 15))),
])
def test_clock_windows_are_read(text: str, expected: tuple[time | None, time | None]) -> None:
    assert parse_window(text) == expected


@pytest.mark.parametrize("text", [
    "what was the highest temperature?", "between 10:30 and 10:15", "after 25:00",
    "did fan 3 drop before the alarm?",
])
def test_no_usable_window(text: str) -> None:
    assert parse_window(text) is None


def test_clock_time_is_placed_on_the_day_of_the_data() -> None:
    day = datetime(2026, 11, 18, 9, 0, 30, tzinfo=UTC)
    assert on_day(day, time(10, 15)) == datetime(2026, 11, 18, 10, 15, tzinfo=UTC)
    assert on_day(day, None) is None
