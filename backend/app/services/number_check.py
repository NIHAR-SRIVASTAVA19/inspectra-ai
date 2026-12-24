"""Do the numbers in a sentence really come from the evidence it cites? (FR-6)

Comparing digits alone is not enough: "peaked at 59 C" would pass because the evidence says
"10:59". So times and dates are compared only with times and dates, minimum / maximum / mean
must match that statistic of the cited sensor, and a telemetry statement must be about the
sensor it cites. Spelled-out numbers count too.

Known limit: this proves the numbers, not that every word is a faithful paraphrase."""
import re
from dataclasses import dataclass, field

from app.schemas.provenance import EvidenceKind
from app.telemetry.sensors import mentioned_sensors

_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
          r"sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_DATE = re.compile(
    r"\b(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})(?!\d)"
    rf"|\b(?P<d2>\d{{1,2}})(?:st|nd|rd|th)?\s+{_MONTH}\b(?:,?\s+(?P<y2>\d{{4}}))?"
    rf"|\b{_MONTH}\s+(?P<d3>\d{{1,2}})(?:st|nd|rd|th)?\b(?!:)(?:,?\s+(?P<y3>\d{{4}}))?", re.I)
_CLOCK = re.compile(r"T?(?<!\d)(\d{1,2}):([0-5]\d)(?::[0-5]\d(?:\.\d+)?)?(?:\s*([ap])\.?m\b\.?)?"
                    r"(?:Z|\+00:00)?", re.I)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_CUT = "\u241f"  # marks a removed date or time, so patterns cannot reach across it

_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_WORDS = "|".join([*_UNITS, *_TENS, "hundred", "thousand"])
_SPELLED = re.compile(rf"\b(?:{_WORDS})(?:(?:[\s-]+|\s+and\s+)(?:{_WORDS}))*\b", re.I)
_UNIT_AFTER = re.compile(r"\s*(?:degrees?|percent|%|rpm|revolutions|watts?|kilowatts?|celsius)\b",
                         re.I)

_STAT = re.compile(
    r"\b(?:(?P<min>min(?:imum)?|lowest)|(?P<max>max(?:imum)?|highest|peak(?:ed|s)?)"
    rf"|(?P<mean>mean|average[ds]?))\b(?P<gap>[^\d;,.{_CUT}]{{0,60}}?)(?P<value>\d+(?:[.,]\d+)*)"
    r"(?![\d.,]*\d|\s*(?:readings?|times|minutes?|samples?|servers?|fans?|racks?)\b)", re.I)
_LIMIT_WORD = re.compile(r"\b(?:allowed|permitted|limits?|thresholds?|permissible|exceed\w*|above|"
                         r"below|outside|over|under|than|range)\b", re.I)


@dataclass(frozen=True)
class Cited:
    """One piece of cited evidence, as text."""

    kind: str
    label: str
    text: str

    @property
    def is_telemetry(self) -> bool:
        return self.kind == EvidenceKind.TELEMETRY_ANALYSIS


@dataclass
class _Parts:
    values: set[str] = field(default_factory=set)
    times: set[str] = field(default_factory=set)
    days: set[str] = field(default_factory=set)
    years: set[str] = field(default_factory=set)
    rest: str = ""  # the text with dates and times cut out


def _norm(raw: str) -> str:
    n = re.sub(r",(?=\d{3}(?:\D|$))", "", raw).replace(",", ".")
    return n.rstrip("0").rstrip(".") if "." in n else n


def _parts(text: str) -> _Parts:
    out = _Parts()

    def cut_date(m: re.Match[str]) -> str:
        g = m.groupdict()
        out.days.add(str(int(g["d"] or g["d2"] or g["d3"])))
        if year := g["y"] or g["y2"] or g["y3"]:
            out.years.add(year)
        return _CUT

    def cut_clock(m: re.Match[str]) -> str:
        hour = int(m[1])
        if m[3]:
            hour = hour % 12 + (12 if m[3].lower() == "p" else 0)
        out.times.add(f"{hour:02d}:{m[2]}")
        return _CUT

    out.rest = _CLOCK.sub(cut_clock, _DATE.sub(cut_date, text))
    out.values = {_norm(n) for n in _NUMBER.findall(out.rest)}
    return out


def _spelled_value(words: str) -> int:
    total = current = 0
    for w in re.split(r"[\s-]+", words.lower()):
        if w == "hundred":
            current = max(current, 1) * 100
        elif w == "thousand":
            total, current = total + max(current, 1) * 1000, 0
        elif w != "and":
            current += _UNITS.get(w, _TENS.get(w, 0))
    return total + current


def _spelled_unsupported(text: str, evidence: str, values: set[str]) -> set[str]:
    """Spelled-out quantities that the evidence has neither as a word nor as digits. Small
    counts without a unit ("two findings") are ordinary language, not readings."""
    seen = {m.group().lower() for m in _SPELLED.finditer(evidence)}
    bad = set()
    for m in _SPELLED.finditer(text):
        value = _spelled_value(m.group())
        is_reading = value > 10 or bool(_UNIT_AFTER.match(text[m.end():]))
        if is_reading and m.group().lower() not in seen and str(value) not in values:
            bad.add(m.group())
    return bad


def unsupported_numbers(text: str, evidence: str) -> set[str]:
    """Numbers, dates and times in `text` that `evidence` does not contain."""
    said, known = _parts(text), _parts(evidence)
    return ((said.values - known.values - known.years) | (said.times - known.times)
            | (said.days - known.days) | (said.years - known.years - known.values)
            | _spelled_unsupported(said.rest, known.rest, known.values))


def _sensor(e: Cited) -> str:
    return e.label.rsplit(":", 1)[-1].strip()


def _misattributed(text: str, cited: list[Cited]) -> str | None:
    telemetry = [e for e in cited if e.is_telemetry]
    if not telemetry:
        return None
    named = set(mentioned_sensors(text))
    if named and len(telemetry) == len(cited) and not named & {_sensor(e) for e in telemetry}:
        return f"it talks about {', '.join(sorted(named))} but cites another sensor"
    about = [e for e in telemetry if _sensor(e) in named] or telemetry
    others = _parts(" ".join(e.text for e in cited if not e.is_telemetry)).values
    stats: dict[str, set[str]] = {"min": set(), "max": set(), "mean": set()}
    limits: set[str] = set()
    for e in about:
        rest = _parts(e.text).rest
        for name, found in stats.items():
            found.update(_norm(v) for v in re.findall(rf"\b{name} (\d+(?:\.\d+)?)", rest))
        if m := re.search(r"(?:allowed(?: range)?|limit) ([\d.]+(?: to [\d.]+)?)", rest):
            limits.update(_norm(v) for v in _NUMBER.findall(m[1]))
    if not any(stats.values()):
        return None  # a single reading has no statistics to mix up
    rest = _parts(text).rest
    for m in _STAT.finditer(rest):
        value, name = _norm(m["value"]), str(m.lastgroup and next(
            k for k in ("min", "max", "mean") if m[k]))
        if value in stats[name] or value in others:
            continue
        if value in limits and _LIMIT_WORD.search(rest):
            continue
        return f"{value} is not the {name} of the cited telemetry"
    return None


def why_unsupported(text: str, cited: list[Cited]) -> str | None:
    """The reason the sentence may not be shown, or None when its numbers check out."""
    extra = unsupported_numbers(text, " ".join(f"{e.label} {e.text}" for e in cited))
    if extra:
        return f"numbers {sorted(extra)} are not in the cited evidence"
    return _misattributed(text, cited)
