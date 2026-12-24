"""Clock times named in a question ("between 10:15 and 10:30"), read as UTC like the data."""
import re
from datetime import datetime, time

_CLOCK = r"([01]?\d|2[0-3]):([0-5]\d)"
_BETWEEN = re.compile(rf"\b(?:between|from)\s+{_CLOCK}\s+(?:and|to|until|-)\s+{_CLOCK}", re.I)
_AFTER = re.compile(rf"\b(?:after|since)\s+{_CLOCK}", re.I)
_BEFORE = re.compile(rf"\b(?:before|until)\s+{_CLOCK}", re.I)

Window = tuple[time | None, time | None]


def parse_window(text: str) -> Window | None:
    """(start, end), either side open. None when the question names no usable window."""
    if m := _BETWEEN.search(text):
        return _ordered(time(int(m[1]), int(m[2])), time(int(m[3]), int(m[4])))
    after, before = _AFTER.search(text), _BEFORE.search(text)
    if not (after or before):
        return None
    return _ordered(time(int(after[1]), int(after[2])) if after else None,
                    time(int(before[1]), int(before[2])) if before else None)


def _ordered(start: time | None, end: time | None) -> Window | None:
    return None if start and end and start > end else (start, end)


def on_day(day: datetime, clock: time | None) -> datetime | None:
    """The clock time on the date (and timezone) of `day`."""
    if clock is None:
        return None
    return day.replace(hour=clock.hour, minute=clock.minute, second=0, microsecond=0)
