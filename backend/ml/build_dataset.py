"""Build, validate and split the intent dataset.

Reads backend/ml/data/intents/<label>.txt (one example per line), validates quality,
writes intents.csv and grouped, stratified 70/15/15 splits (no near-duplicate leakage).
Nothing is written unless every check passes.

Run:  cd backend && python -m ml.build_dataset
"""
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from ml.preprocess import normalize

DATA = Path(__file__).parent / "data"
OUT_OF_SCOPE = "out_of_scope"
LABELS = [
    "asset_information", "technical_explanation", "historical_investigation",
    "telemetry_investigation", "procedure_lookup", "finding_recording",
    "report_generation", "general_conversation", OUT_OF_SCOPE,
]
PER_CLASS = 500
SPLIT = {"train": 350, "val": 75, "test": 75}  # per class
NEAR_DUP = 0.80  # cosine threshold: such rows must stay in the same split
SEED = 42

Row = tuple[str, str]  # (text, label)


def load() -> list[Row]:
    rows: list[Row] = []
    for label in LABELS:
        for line in (DATA / "intents" / f"{label}.txt").read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append((line.strip(), label))
    return rows


def _key(text: str) -> str:
    """Two rows with the same key are the same input to the model (ids and numbers masked)."""
    normalized = normalize(text)
    # punctuation-only differences are duplicates; symbol-only rows keep their symbols
    return "".join(c for c in normalized if c.isalnum() or c == " ").strip() or normalized


def validate(rows: list[Row]) -> list[str]:
    errors: list[str] = []
    counts = Counter(label for _, label in rows)
    for label in LABELS:
        if counts[label] != PER_CLASS:
            errors.append(f"{label}: {counts[label]} rows (expected {PER_CLASS})")
    seen: dict[str, str] = {}
    for text, label in rows:
        key = _key(text)
        if key in seen:
            errors.append(f"duplicate after masking: {text!r} ({seen[key]} / {label})")
        seen[key] = label
    return errors


def near_duplicate_pairs(texts: list[str]) -> list[tuple[int, int]]:
    """Index pairs (i < j) whose TF-IDF cosine similarity is >= NEAR_DUP."""
    matrix = TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2)).fit_transform(texts)
    pairs: list[tuple[int, int]] = []
    for start in range(0, len(texts), 1000):  # in blocks, so memory stays flat as data grows
        similarity = linear_kernel(matrix[start:start + 1000], matrix)  # rows are unit length
        for i, j in zip(*np.where(similarity >= NEAR_DUP - 1e-9), strict=True):
            if start + i < j:
                pairs.append((int(start + i), int(j)))
    return pairs


def components(texts: list[str]) -> list[int]:
    """Union near-duplicate rows (union-find); return a group id per row."""
    parent = list(range(len(texts)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in near_duplicate_pairs(texts):
        parent[find(i)] = find(j)
    return [find(i) for i in range(len(texts))]


def mixed_label_groups(rows: list[Row], groups: list[int]) -> list[list[Row]]:
    by_group: dict[int, list[Row]] = defaultdict(list)
    for row, group in zip(rows, groups, strict=True):
        by_group[group].append(row)
    return [g for g in by_group.values() if len({label for _, label in g}) > 1]


def split(rows: list[Row], groups: list[int],
          sizes: dict[str, int] = SPLIT) -> dict[str, list[Row]]:
    """Place each whole group (even a mixed-label one) in one split, filling every per-class
    quota exactly. Raises ValueError otherwise; never returns a skewed or incomplete split.

    The placement is greedy and never moves a group once placed, so it can fail although some
    other arrangement would have worked."""
    by_group: dict[int, list[Row]] = defaultdict(list)
    for row, group in zip(rows, groups, strict=True):
        by_group[group].append(row)
    items = list(by_group.values())
    random.Random(SEED).shuffle(items)
    items.sort(key=len, reverse=True)  # big groups first; single rows fill the gaps exactly

    remaining = {name: {label: size for label in LABELS} for name, size in sizes.items()}
    out: dict[str, list[Row]] = {name: [] for name in sizes}
    for members in items:
        need = Counter(label for _, label in members)
        fits = [n for n in sizes if all(remaining[n][lab] >= c for lab, c in need.items())]
        if not fits:
            raise ValueError(f"near-duplicate group of {len(members)} rows fits no split "
                             f"(greedy placement; another arrangement may exist): "
                             f"{members[0][0]!r}")
        # the split with the largest share of its quota still empty
        name = max(fits, key=lambda n: sum(remaining[n][lab] / sizes[n] for lab in need))
        out[name].extend(members)
        for label, count in need.items():
            remaining[name][label] -= count
    if errors := quota_errors(out, sizes):
        raise ValueError("incomplete split: " + "; ".join(errors))
    for name in out:
        out[name].sort(key=lambda r: LABELS.index(r[1]))
    return out


def quota_errors(parts: dict[str, list[Row]], sizes: dict[str, int] = SPLIT) -> list[str]:
    """Every split must hold exactly its quota of every class (so no class can be missing)."""
    errors: list[str] = []
    for name, size in sizes.items():
        counts = Counter(label for _, label in parts.get(name, []))
        for label in LABELS:
            if counts[label] == 0:
                errors.append(f"{name}: class {label} is missing")
            elif counts[label] != size:
                errors.append(f"{name}: {label} has {counts[label]} rows (expected {size})")
    return errors


def leaks(parts: dict[str, list[Row]]) -> list[tuple[str, str]]:
    """Near-duplicate pairs that sit in different splits (must be empty)."""
    texts = [t for part in parts.values() for t, _ in part]
    owner = [name for name, part in parts.items() for _ in part]
    return [(texts[i], texts[j]) for i, j in near_duplicate_pairs(texts) if owner[i] != owner[j]]


def write_csv(path: Path, rows: list[Row]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        w.writerows(rows)


def _fail(title: str, details: list[str]) -> int:
    print(f"{title}\n" + "\n".join(details[:40]))
    return 1


def main() -> int:
    rows = load()
    if errors := validate(rows):
        return _fail("VALIDATION FAILED", errors)

    groups = components([t for t, _ in rows])
    if mixed := mixed_label_groups(rows, groups):
        return _fail("AMBIGUOUS: near-identical rows with different labels",
                     [str(g) for g in mixed])

    try:
        parts = split(rows, groups)
    except ValueError as error:
        return _fail("SPLIT FAILED", [str(error)])
    if errors := quota_errors(parts):  # last gate before anything is written
        return _fail("SPLIT FAILED", errors)
    if leaked := leaks(parts):
        return _fail("LEAKAGE between splits", [str(p) for p in leaked])

    write_csv(DATA / "intents.csv", rows)
    (DATA / "splits").mkdir(exist_ok=True)
    for name, part in parts.items():
        write_csv(DATA / "splits" / f"{name}.csv", part)
        print(f"{name}: {len(part)}  {dict(Counter(lab for _, lab in part))}")
    multi = sum(1 for size in Counter(groups).values() if size > 1)
    lengths = [len(t.split()) for t, _ in rows]
    print(f"rows={len(rows)} classes={len(LABELS)} near-dup groups={multi}")
    print(f"length words: min={min(lengths)} median={int(np.median(lengths))} max={max(lengths)}")
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
