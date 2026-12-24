"""Times named in a question, read as UTC like the data.

Understood: clock times in 24-hour or am/pm form ("between 10:15 and 10:30", "after 2:15 pm",
"at 10:20") and calendar dates ("on 18 November", "2026-11-18"). Anything else that limits the
time ("last winter", "in the last 30 minutes", "between 10 and 11") is reported as unread, so the
caller can ask for a clearer time. It must never be ignored: statistics for a different period
would then be given as the answer."""
import re
from dataclasses import dataclass
from datetime import date, datetime, time

_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december")
_MONTH = r"(" + "|".join(f"{m[:3]}(?:{m[3:]})?" if m[3:] else m for m in _MONTHS) + r"|sept)"
_CLOCK = r"(\d{1,2})(?::([0-5]\d))?(?::[0-5]\d)?(?:\s*([ap])\.?m\b\.?)?(?![\d:])"
_AND = r"\s*(?:and|to|until|till|-|\u2013)\s*"

_BETWEEN = re.compile(rf"\b(?:between|from)\s+{_CLOCK}{_AND}{_CLOCK}", re.I)
_AFTER = re.compile(rf"\b(?:after|since|from)\s+{_CLOCK}", re.I)
_BEFORE = re.compile(rf"\b(?:before|until|till)\s+{_CLOCK}", re.I)
_AT = re.compile(rf"\b(?:at|around|about|near)\s+{_CLOCK}", re.I)
_ANY_CLOCK = re.compile(r"\b(\d{1,2}):(\d{2})\b|\b\d{1,2}\s*[ap]\.?m\b", re.I)

_ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})(?!\d)")
_DAY_MONTH = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH}\b(?:,?\s+(\d{{4}}))?",
                        re.I)
_MONTH_DAY = re.compile(rf"\b{_MONTH}\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?!:)(?:,?\s+(\d{{4}}))?",
                        re.I)
_PERIOD = (r"(?:seconds?|minutes?|mins?|hours?|hrs?|days?|nights?|weeks?|weekend|months?|quarters?|"
           r"years?|winter|spring|summer|autumn|fall|"
           r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)")
_UNREADABLE = re.compile(
    rf"\b(?:last|past|previous|first|final)\s+(?:[\w-]+\s+)?{_PERIOD}\b"
    rf"|\b[\w-]+\s+{_PERIOD}\s+ago\b|\byesterday\b"
    rf"|\b(?:in|during|last|since)\s+{_MONTH}\b(?!\s+\d)", re.I)
# "between 10 and 11": probably hours, but it could be anything. With a unit it is a value.
_BARE_RANGE = re.compile(
    r"\bbetween\s+(?:1?\d|2[0-4])\s+and\s+(?:1?\d|2[0-4])\b"
    r"(?!\s*(?:\u00b0|%|[ckw]\b|degrees?|percent|rpm|watts?|kw|celsius|fans?|racks?|servers?)|[.:]\d)",
    re.I)

Window = tuple[time | None, time | None]


@dataclass(frozen=True)
class Day:
    month: int
    day: int
    year: int | None = None

    def on(self, reference: datetime) -> date | None:
        """This calendar date; a missing year is taken from the data."""
        try:
            return date(self.year or reference.year, self.month, self.day)
        except ValueError:
            return None


@dataclass(frozen=True)
class TimeRequest:
    """What the question said about time. `unread`: it named a time we could not use."""

    window: Window = (None, None)
    moment: time | None = None
    day: Day | None = None
    unread: bool = False


def _clock(hour: str, minute: str | None, half: str | None) -> time | None:
    if minute is None and half is None:
        return None  # a bare number is not a time
    h = int(hour)
    if half:
        if h == 0 or (h > 12 and half.lower() == "a"):
            return None
        if half.lower() == "p" and h < 12:
            h += 12
        elif half.lower() == "a" and h == 12:
            h = 0
    return time(h, int(minute or 0)) if h < 24 else None


def _between(m: re.Match[str]) -> Window | None:
    """'1 and 2 pm' and '11:30 to 1:15 pm' carry the am/pm of the second time over."""
    end = _clock(m[4], m[5], m[6])
    for half in ([m[3]] if m[3] else [m[6], "a"] if m[6] else [None]):
        start = _clock(m[1], m[2], half)
        if start and end and start <= end:
            return start, end
    return None


def parse_window(text: str) -> Window | None:
    """(start, end), either side open. None when the question names no usable window."""
    if m := _BETWEEN.search(text):
        window = _between(m)
        if window or m[2] or m[3] or m[5] or m[6]:
            return window
    after, before = _AFTER.search(text), _BEFORE.search(text)
    start = _clock(after[1], after[2], after[3]) if after else None
    end = _clock(before[1], before[2], before[3]) if before else None
    if start is None and end is None:
        return None
    return None if start and end and start > end else (start, end)


def _parse_day(text: str) -> Day | None:
    if m := _ISO_DATE.search(text):
        return Day(int(m[2]), int(m[3]), int(m[1]))
    if m := _DAY_MONTH.search(text):
        return Day(_month(m[2]), int(m[1]), int(m[3]) if m[3] else None)
    if m := _MONTH_DAY.search(text):
        return Day(_month(m[1]), int(m[2]), int(m[3]) if m[3] else None)
    return None


def _month(name: str) -> int:
    return next(i for i, m in enumerate(_MONTHS, 1) if m.startswith(name[:3].lower()))


def read_time(text: str) -> TimeRequest | None:
    """Everything the question says about time, or None if it says nothing."""
    if _UNREADABLE.search(text) or _BARE_RANGE.search(text):
        return TimeRequest(unread=True)
    day = _parse_day(text)
    if window := parse_window(text):
        return TimeRequest(window=window, day=day)
    if _BETWEEN.search(text) and _ANY_CLOCK.search(text):
        return TimeRequest(unread=True)  # reversed or impossible range
    if (m := _AT.search(text)) and (moment := _clock(m[1], m[2], m[3])):
        return TimeRequest(moment=moment, day=day)
    if _ANY_CLOCK.search(text):
        return TimeRequest(unread=True)
    return TimeRequest(day=day) if day else None


def on_day(day: datetime, clock: time | None) -> datetime | None:
    """The clock time on the date (and timezone) of `day`."""
    if clock is None:
        return None
    return day.replace(hour=clock.hour, minute=clock.minute, second=0, microsecond=0)
