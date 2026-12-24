from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel

CONFIG = Path(__file__).parent / "thresholds.yaml"


class Threshold(BaseModel):
    min: float | None = None
    max: float | None = None
    unit: str
    source: str

    def is_exceeded(self, value: float) -> bool:
        return (self.min is not None and value < self.min) or (
            self.max is not None and value > self.max
        )


@lru_cache
def load_thresholds(path: Path = CONFIG) -> dict[str, Threshold]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {name: Threshold(**spec) for name, spec in raw.items()}
