import pytest

from app.db.models import TelemetryAnalysisResult
from app.services.finding_suggestions import describe

pytestmark = pytest.mark.unit


def _result(low: float, high: float, count: int, **limits: float) -> TelemetryAnalysisResult:
    return TelemetryAnalysisResult(
        sensor_name="humidity", min_value=low, max_value=high, exceedance_count=count,
        analysis_data={
            "threshold": {"unit": "%", "source": "manual", **limits},
            "min_at": "2026-11-18T09:03:00Z", "max_at": "2026-11-18T10:05:00Z",
            "exceedances": [{"timestamp": "2026-11-18T10:05:00Z", "value": high}] * count})


def test_each_side_of_the_limits_is_described_with_the_measured_numbers() -> None:
    assert describe(_result(43.5, 84.6, 3, min=20, max=80)) == (
        "Humidity above its limit",
        "Humidity was above the limit of 80 % in 3 readings, first at 10:05 UTC on 2026-11-18. "
        "The highest was 84.6 % at 10:05 UTC.")
    assert describe(_result(15, 60, 1, min=20, max=80)) == (
        "Humidity below its limit",
        "Humidity was below the limit of 20 % in 1 reading, first at 10:05 UTC on 2026-11-18. "
        "The lowest was 15 % at 09:03 UTC.")
    both = describe(_result(15, 90, 4, min=20, max=80))
    assert both and both[0] == "Humidity outside its limits" and "from 15 to 90 %" in both[1]


def test_a_sensor_within_its_limits_or_without_any_is_not_a_finding() -> None:
    assert describe(_result(40, 60, 0, min=20, max=80)) is None
    unlimited = _result(40, 60, 0)
    unlimited.analysis_data = {"threshold": None, "exceedances": []}
    assert describe(unlimited) is None
