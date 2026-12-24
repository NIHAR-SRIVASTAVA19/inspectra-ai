import pytest

from app.services.metrics import _percentile

pytestmark = pytest.mark.unit


def test_nearest_rank_percentiles() -> None:
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert _percentile(values, 0.5) == 30.0 and _percentile(values, 0.95) == 50.0
    assert _percentile([7.0], 0.95) == 7.0 and _percentile([], 0.5) is None
