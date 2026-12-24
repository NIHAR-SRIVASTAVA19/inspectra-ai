from datetime import UTC, datetime

import pytest

from app.telemetry.analysis import analyze_all, analyze_sensor
from app.telemetry.parser import TelemetryValidationError, parse_telemetry_csv
from app.telemetry.thresholds import Threshold, load_thresholds

pytestmark = pytest.mark.unit

CSV = (
    b"timestamp,temperature_inlet_c,fan_speed_rpm,extra_col\n"
    b"2026-01-01T10:00:00Z,20,6000,x\n"
    b"2026-01-01T10:01:00Z,30,5900,x\n"
    b"2026-01-01T10:02:00Z,,2500,x\n"          # missing inlet
    b"2026-01-01T10:03:00Z,28,abc,x\n"         # non-numeric fan
    b"bad-time,25,6000,x\n"                    # rejected row
    b"2026-01-01T10:01:00Z,99,1,x\n"           # duplicate timestamp, rejected
    b"2026-01-01T10:04:00Z,-999,6100,x\n"      # sentinel out of physical range
)


def test_parser_validates_rows_and_never_converts_missing_to_zero() -> None:
    p = parse_telemetry_csv(CSV)
    assert p.rows_total == 7 and p.rows_accepted == 5
    assert {(e.source_row_number, e.reason) for e in p.row_errors} == {
        (6, "unparseable timestamp"), (7, "duplicate timestamp")}
    assert p.unknown_columns == ["extra_col"]
    inlet = {r.source_row_number: r for r in p.readings if r.sensor_name == "temperature_inlet"}
    assert inlet[4].value is None and not inlet[4].is_valid and "missing" in str(
        inlet[4].validation_message)
    assert inlet[8].value is None and "outside physical range" in str(inlet[8].validation_message)
    fan = {r.source_row_number: r for r in p.readings if r.sensor_name == "fan_speed"}
    assert fan[5].value is None and "non-numeric" in str(fan[5].validation_message)
    assert all(r.value != 0 for r in p.readings if not r.is_valid)


def test_naive_timestamps_are_utc_and_output_sorted() -> None:
    raw = b"timestamp,humidity_pct\n2026-01-01 10:05:00,40\n2026-01-01 10:00:00,41\n"
    p = parse_telemetry_csv(raw)
    stamps = [r.timestamp for r in p.readings]
    assert stamps == sorted(stamps)
    assert stamps[0] == datetime(2026, 1, 1, 10, 0, tzinfo=UTC)


def test_unusable_files_are_rejected() -> None:
    with pytest.raises(TelemetryValidationError, match="timestamp"):
        parse_telemetry_csv(b"time,temperature_inlet_c\n1,2\n")
    with pytest.raises(TelemetryValidationError, match="No known sensor"):
        parse_telemetry_csv(b"timestamp,foo\n2026-01-01T00:00:00Z,1\n")


def test_analysis_matches_hand_calculation() -> None:
    readings = parse_telemetry_csv(CSV).readings
    th = Threshold(max=27.0, unit="C", source="test")
    a = analyze_sensor("temperature_inlet", readings, th)
    assert a is not None
    # valid inlet values: 20, 30, 28 -> min 20, max 30, mean 26, two above 27
    assert (a.min_value, a.max_value, a.mean_value) == (20.0, 30.0, 26.0)
    assert a.valid_count == 3 and a.invalid_count == 2
    assert a.exceedance_count == 2
    assert [e.value for e in a.exceedances] == [30.0, 28.0]
    assert [e.source_row_number for e in a.exceedances] == [3, 5]


def test_analysis_window_and_below_threshold() -> None:
    readings = parse_telemetry_csv(CSV).readings
    start = datetime(2026, 1, 1, 10, 1, tzinfo=UTC)
    end = datetime(2026, 1, 1, 10, 3, tzinfo=UTC)
    fan = analyze_sensor("fan_speed", readings, Threshold(min=3000, unit="rpm", source="t"),
                         start, end)
    assert fan is not None
    # window 10:01-10:03 valid fan values: 5900 and 2500 ('abc' is invalid)
    assert fan.min_value == 2500 and fan.max_value == 5900 and fan.mean_value == 4200
    assert fan.exceedance_count == 1 and fan.exceedances[0].value == 2500
    assert analyze_sensor("humidity", readings, None) is None


def test_all_missing_gives_null_stats_not_zero() -> None:
    readings = parse_telemetry_csv(b"timestamp,humidity_pct\n2026-01-01T00:00:00Z,\n").readings
    (a,) = analyze_all(readings, load_thresholds())
    assert a.min_value is None and a.mean_value is None and a.exceedance_count == 0
    assert a.valid_count == 0 and a.invalid_count == 1


def test_thresholds_config_covers_all_sensors() -> None:
    th = load_thresholds()
    assert th["temperature_exhaust"].max == 38.0 and th["fan_speed"].min == 3000
    assert th["humidity"].is_exceeded(85) and not th["humidity"].is_exceeded(50)
