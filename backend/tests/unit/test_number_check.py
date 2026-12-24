"""Each false sentence here passed the old check, which only compared digits."""
import pytest

from app.services.number_check import Cited, unsupported_numbers, why_unsupported

pytestmark = pytest.mark.unit

EXHAUST = Cited("telemetry_analysis", "telemetry analysis: temperature_exhaust",
                "temperature_exhaust (C) between 2026-11-18 09:00 and 10:59 UTC: min 30.1, "
                "max 41.9, mean 34.2; maximum allowed 38; 39 readings outside the limit; "
                "maximum first reached at 2026-11-18T10:41:00Z; first outside the limit at "
                "2026-11-18T10:30:00Z (value 38.8, CSV row 93).")
INLET = Cited("telemetry_analysis", "telemetry analysis: temperature_inlet",
              "temperature_inlet (C) between 2026-11-18 09:00 and 10:59 UTC: min 22.2, "
              "max 27.8, mean 23.5; maximum allowed 27; 12 readings outside the limit.")
MANUAL = Cited("document_chunk", "Manual, p.1", "The maximum exhaust temperature is 38 C. "
               "The replacement takes twenty minutes.")
NARRATION = Cited("transcript_chunk", "demo.mp4 transcript @22.0s",
                  "The display shows fan three at twenty four hundred RPM.")


@pytest.mark.parametrize("claim", [
    "The maximum exhaust temperature was 45.2 C.",  # not in the evidence at all
    "The exhaust peaked at 59 C.",  # 59 is only the minutes of 10:59
    "The mean exhaust temperature was 18 C.",  # 18 is only the day of the month
    "The minimum was 41.9 C and the maximum was 30.1 C.",  # swapped
    "The average exhaust temperature was 41.9 C.",  # the maximum, called the average
    "The highest exhaust temperature was 38 C.",  # the limit, called a reading
    "The exhaust reached forty-five degrees.",  # spelled out
    "Fan speed peaked at 41.9 rpm.",  # another sensor
    "The maximum was first reached at 11:41 UTC.",  # wrong time
    "The maximum was reached on 19 November 2026.",  # wrong day
])
def test_false_numbers_are_rejected(claim: str) -> None:
    assert why_unsupported(claim, [EXHAUST]) is not None


@pytest.mark.parametrize("claim", [
    "The exhaust temperature had a minimum of 30.1 C, a maximum of 41.9 C and a mean of 34.2 C.",
    "Exhaust temperature peaked at 41.9 C at 10:41 UTC on 18 November 2026.",
    "The maximum was first reached at 2026-11-18T10:41:00Z.",
    "It peaked at 41.9 C at 10:41 am.",
    "The maximum allowed exhaust temperature is 38 C, with 39 readings outside the limit.",
    "The maximum was exceeded by 39 readings.",
    "temperature_exhaust was first outside the limit with a value of 38.8 (CSV row 93).",
    "Two things stand out: the exhaust was hot, and the limit of 38 C was exceeded.",
])
def test_true_sentences_still_pass(claim: str) -> None:
    assert why_unsupported(claim, [EXHAUST]) is None


def test_with_two_sensors_the_statistic_must_belong_to_the_one_named() -> None:
    cited = [EXHAUST, INLET]
    assert why_unsupported("The inlet temperature peaked at 41.9 C.", cited)
    assert why_unsupported("The inlet temperature peaked at 27.8 C.", cited) is None


def test_a_manual_limit_may_be_quoted_next_to_the_readings() -> None:
    claim = "The exhaust reached a maximum of 41.9 C; the maximum exhaust temperature is 38 C."
    assert why_unsupported(claim, [EXHAUST, MANUAL]) is None


def test_spelled_numbers_match_the_same_words_or_digits() -> None:
    assert why_unsupported("Replacement takes twenty minutes.", [MANUAL]) is None
    assert why_unsupported("Fan three shows twenty four hundred RPM.", [NARRATION]) is None
    assert why_unsupported("Fan three shows twenty six hundred RPM.", [NARRATION])
    assert why_unsupported("The limit is thirty-eight degrees.", [MANUAL]) is None


def test_a_rewritten_finding_may_not_change_a_time() -> None:
    assert unsupported_numbers("Fan alarm at 10:51.", "the fan alarm went off at 10:15")
    assert not unsupported_numbers("Fan alarm at 14:15.", "the fan alarm went off at 2:15 pm")
