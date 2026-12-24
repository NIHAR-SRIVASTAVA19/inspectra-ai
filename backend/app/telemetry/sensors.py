"""Known sensor columns: CSV column -> normalised sensor name, unit, physical validity range."""
from dataclasses import dataclass


@dataclass(frozen=True)
class SensorSpec:
    name: str
    unit: str
    valid_min: float
    valid_max: float


SENSORS: dict[str, SensorSpec] = {
    "temperature_inlet_c": SensorSpec("temperature_inlet", "C", -20.0, 120.0),
    "temperature_exhaust_c": SensorSpec("temperature_exhaust", "C", -20.0, 120.0),
    "fan_speed_rpm": SensorSpec("fan_speed", "rpm", 0.0, 30000.0),
    "power_draw_w": SensorSpec("power_draw", "W", 0.0, 100000.0),
    "humidity_pct": SensorSpec("humidity", "%", 0.0, 100.0),
}
TIMESTAMP_COLUMN = "timestamp"
