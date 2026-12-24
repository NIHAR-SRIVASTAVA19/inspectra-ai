"""Generate the synthetic telemetry CSV for the demo asset (Server Rack R-12).

Scenario (2 hours, 1-minute samples, seeded): around 10:20 a cooling fan degrades, fan speed
falls below its minimum and the exhaust temperature climbs past its limit. Deliberate data
faults are injected so ingestion validation can be demonstrated and tested.

Run:  python data/synthetic/make_telemetry.py
"""
import csv
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

OUT = Path(__file__).parent / "telemetry_r12.csv"
START = datetime(2026, 11, 18, 9, 0, tzinfo=UTC)
MINUTES = 120
HEADER = ["timestamp", "temperature_inlet_c", "temperature_exhaust_c", "fan_speed_rpm",
          "power_draw_w", "humidity_pct"]


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def main() -> None:
    rng = random.Random(42)
    rows: list[list[str]] = []
    for m in range(MINUTES):
        ts = START + timedelta(minutes=m)
        degrade = clamp01((m - 80) / 30)  # starts at 10:20, full effect at 10:50
        inlet = 22.5 + rng.uniform(-0.3, 0.3) + 5.0 * degrade
        exhaust = 33.0 + rng.uniform(-0.5, 0.5) + 8.5 * degrade
        fan = 6200 + rng.uniform(-80, 80) - 3900 * degrade
        power = 4200 + rng.uniform(-60, 60) + 600 * degrade
        humidity = 45 + rng.uniform(-1.5, 1.5)
        if 65 <= m <= 67:  # 10:05-10:07 humidity excursion
            humidity = 83 + rng.uniform(0, 2)
        if m == 101:  # 10:41 power spike
            power = 5120
        rows.append([ts.strftime("%Y-%m-%dT%H:%M:%SZ"), f"{inlet:.1f}", f"{exhaust:.1f}",
                     f"{fan:.0f}", f"{power:.0f}", f"{humidity:.1f}"])

    # ---- injected faults (indexes are 0-based data rows; CSV line = index + 2) ----
    rows[30][1] = ""                      # missing inlet temperature
    for i in (62, 63, 64):
        rows[i][3] = ""                   # 3 missing fan readings
    rows[75][4] = "ERR"                   # non-numeric power
    rows[90][5] = "-999"                  # sentinel humidity (out of physical range)
    rows[100][0] = "not-a-time"           # unparseable timestamp -> row rejected
    rows.insert(51, list(rows[50]))       # duplicate timestamp row

    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} data rows)")


if __name__ == "__main__":
    main()
