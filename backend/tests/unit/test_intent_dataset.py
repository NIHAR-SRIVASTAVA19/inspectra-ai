"""Dataset acceptance criteria from the ML pipeline plan."""
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from ml import build_dataset as b

pytestmark = pytest.mark.unit
DATA = Path(__file__).resolve().parents[2] / "ml" / "data"


def _split_rows() -> dict[str, list[tuple[str, str]]]:
    return {name: list(pd.read_csv(DATA / "splits" / f"{name}.csv").itertuples(
        index=False, name=None)) for name in b.SPLIT}


def test_dataset_is_balanced_and_clean() -> None:
    df = pd.read_csv(DATA / "intents.csv")
    rows = list(df.itertuples(index=False, name=None))
    assert set(df.label) == set(b.LABELS)
    assert b.validate(rows) == []  # exact counts, no duplicates even after masking


def test_splits_are_stratified_and_leak_free() -> None:
    parts = _split_rows()
    for name, rows in parts.items():
        assert Counter(label for _, label in rows) == dict.fromkeys(b.LABELS, b.SPLIT[name])
    assert b.leaks(parts) == []


def test_split_files_match_the_source_files() -> None:
    assert Counter(r for part in _split_rows().values() for r in part) == Counter(b.load())


def test_held_out_checks_are_never_trained_on() -> None:
    trained = {b._key(text) for text, _ in b.load()}
    held = list(pd.read_csv(DATA / "challenge.csv").text)
    held += (DATA / "ood.txt").read_text(encoding="utf-8").split("\n")
    assert not [t for t in held if t.strip() and b._key(t) in trained]


def _rows(n: int) -> list[tuple[str, str]]:
    return [(f"row {label} {i}", label) for label in b.LABELS for i in range(n)]


def test_split_never_exceeds_quotas_and_keeps_mixed_groups_together() -> None:
    rows = _rows(10)
    groups = list(range(len(rows)))
    groups[0] = groups[10] = 999  # one group holding two different labels
    groups[1] = groups[2] = groups[3] = 998
    sizes = {"train": 6, "val": 2, "test": 2}
    parts = b.split(rows, groups, sizes)
    for name, part in parts.items():
        assert Counter(label for _, label in part) == dict.fromkeys(b.LABELS, sizes[name])
    for group in ([rows[0], rows[10]], rows[1:4]):
        assert sum(set(group) <= set(part) for part in parts.values()) == 1


def test_split_refuses_a_group_that_cannot_fit() -> None:
    rows = _rows(10)
    groups = [0] * 8 + list(range(8, len(rows)))
    with pytest.raises(ValueError, match="fits no split"):
        b.split(rows, groups, {"train": 6, "val": 2, "test": 2})


def _one_class(monkeypatch: pytest.MonkeyPatch, group_sizes: list[int]
               ) -> tuple[list[tuple[str, str]], list[int]]:
    monkeypatch.setattr(b, "LABELS", ["only"])
    groups = [g for g, size in enumerate(group_sizes) for _ in range(size)]
    return [(f"row {i}", "only") for i in range(len(groups))], groups


def test_split_fills_every_quota_exactly_when_it_can(monkeypatch: pytest.MonkeyPatch) -> None:
    rows, groups = _one_class(monkeypatch, [3, 2, 1, 1, 1, 1, 1])
    parts = b.split(rows, groups, {"train": 6, "val": 2, "test": 2})
    assert [len(p) for p in parts.values()] == [6, 2, 2]


def test_split_reports_greedy_dead_end_although_a_solution_exists(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # 3+3 into train and 4 into val would work, but greedy puts the 4 into train first
    rows, groups = _one_class(monkeypatch, [4, 3, 3])
    with pytest.raises(ValueError, match="another arrangement may exist"):
        b.split(rows, groups, {"train": 6, "val": 4})


def test_split_refuses_to_return_unfilled_quotas() -> None:
    rows = _rows(9)  # one row per class too few
    with pytest.raises(ValueError, match="incomplete split"):
        b.split(rows, list(range(len(rows))), {"train": 6, "val": 2, "test": 2})


def test_missing_class_is_reported() -> None:
    sizes = {"train": 2, "val": 1}
    parts = {"train": _rows(2), "val": [r for r in _rows(1) if r[1] != b.OUT_OF_SCOPE]}
    assert b.quota_errors(parts, sizes) == [f"val: class {b.OUT_OF_SCOPE} is missing"]


def test_nothing_is_written_when_the_split_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    written: list[Path] = []
    monkeypatch.setattr(b, "write_csv", lambda path, rows: written.append(path))
    monkeypatch.setitem(b.SPLIT, "train", b.SPLIT["train"] + 1)  # quotas can no longer be met
    assert b.main() == 1
    assert written == []

