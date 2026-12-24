"""Known sensor columns: CSV column -> normalised sensor name, unit, physical validity range."""
import re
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

_FAN = re.compile(r"\b(?:fans?|rpm|airflow)\b", re.I)
_POWER = re.compile(r"\b(?:power|watt\w*|load|draw\w*)\b", re.I)
_HUMIDITY = re.compile(r"\b(?:humid\w*|moisture)\b", re.I)
_EXHAUST = re.compile(r"\bexhaust\b", re.I)
_INLET = re.compile(r"\b(?:inlet|intake|ambient)\b", re.I)
_TEMPERATURE = re.compile(r"\b(?:temperatures?|temps?)\b", re.I)
_HEAT = re.compile(r"\b(?:hot\w*|heat\w*|overheat\w*|thermal)\b", re.I)


def mentioned_sensors(text: str) -> list[str]:
    """Sensors a text talks about, matched on whole words ("download" is not a load reading).
    A named side wins: "inlet temperature" is the inlet only, "temperature" is both."""
    words = text.replace("_", " ")
    exhaust, inlet = bool(_EXHAUST.search(words)), bool(_INLET.search(words))
    if not (exhaust or inlet):
        both = bool(_TEMPERATURE.search(words))
        exhaust, inlet = both or bool(_HEAT.search(words)), both
    found = {"fan_speed": bool(_FAN.search(words)), "temperature_exhaust": exhaust,
             "temperature_inlet": inlet, "power_draw": bool(_POWER.search(words)),
             "humidity": bool(_HUMIDITY.search(words))}
    return [name for name, hit in found.items() if hit]


def measured_sensors(text: str) -> list[str]:
    """Stricter: temperature sensors count only if temperature is what the text is about, so
    "the intake filter is dusty" is not a statement about inlet temperature."""
    words = text.replace("_", " ")
    is_heat = bool(_TEMPERATURE.search(words) or _HEAT.search(words))
    return [s for s in mentioned_sensors(text) if is_heat or not s.startswith("temperature_")]
