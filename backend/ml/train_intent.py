"""Reproducible intent-classifier training and evaluation.

Pipeline: normalise -> TF-IDF (word 1-2 grams + char 3-5 grams) -> candidate classifier.
Candidates share identical features: LogisticRegression, calibrated LinearSVC, MultinomialNB.
Each split has one job:
  train      -> compare candidates by 5-fold cross-validation, then fit the winner
  val        -> choose the confidence threshold
  test       -> final score; nothing is chosen from it
  challenge, off-topic holdout -> harder checks; nothing is chosen from them either

Run:  cd backend && python -m ml.train_intent
"""
import json
import platform
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from ml.artifact import file_sha256, preprocess_sha256
from ml.build_dataset import OUT_OF_SCOPE, components
from ml.preprocess import has_words, normalize

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA = Path(__file__).parent / "data"
OUT = Path(__file__).parent / "artifacts"
SEED = 42
FOLDS = 5
MIN_ACCEPTED_PRECISION = 0.95  # accepted predictions must be >= 95% correct
MIN_COVERAGE = 0.90  # ...while still answering >= 90% of in-domain validation queries


def features() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), sublinear_tf=True,
                                 min_df=1)),
        ("char", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(3, 5),
                                 sublinear_tf=True, min_df=2)),
    ])


def logistic_regression() -> LogisticRegression:
    """Same regularisation on old and new scikit-learn: 1.10 replaced C with alpha = 1/C.
    (Python 3.11, used by the Docker image, cannot install 1.10, so both must work.)"""
    model = LogisticRegression(max_iter=2000, random_state=SEED)
    newer = "alpha" in model.get_params()
    return model.set_params(**({"alpha": 0.1} if newer else {"C": 10.0}))


def candidates() -> dict[str, Pipeline]:
    clfs = {
        "logistic_regression": logistic_regression(),
        "linear_svm_calibrated": CalibratedClassifierCV(
            LinearSVC(C=1.0, random_state=SEED), method="sigmoid", cv=5),
        "multinomial_nb": MultinomialNB(alpha=0.1),
    }
    return {n: Pipeline([("features", features()), ("clf", c)]) for n, c in clfs.items()}


def cross_validate(train: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Every candidate on the same folds; near-duplicates never straddle a fold."""
    groups = components(list(train.text))
    folds = list(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED)
                 .split(train.text, train.label, groups))
    results: dict[str, dict[str, float]] = {}
    for name in candidates():
        f1s, losses = [], []
        for fit_rows, score_rows in folds:
            pipe = candidates()[name]
            pipe.fit(train.text.iloc[fit_rows], train.label.iloc[fit_rows])
            proba = pipe.predict_proba(train.text.iloc[score_rows])
            truth = train.label.iloc[score_rows]
            f1s.append(f1_score(truth, pipe.classes_[proba.argmax(axis=1)], average="macro"))
            losses.append(log_loss(truth, proba, labels=pipe.classes_))
        results[name] = {"macro_f1_mean": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s)),
                         "log_loss_mean": float(np.mean(losses))}
    return results


def select(results: dict[str, dict[str, float]]) -> str:
    """Candidates within one standard deviation of the best macro-F1 are a tie; among them
    take the lowest log-loss, because the threshold needs trustworthy confidence values."""
    best = max(results.values(), key=lambda r: r["macro_f1_mean"])
    floor = best["macro_f1_mean"] - best["macro_f1_std"]
    tied = [n for n, r in results.items() if r["macro_f1_mean"] >= floor]
    return min(tied, key=lambda n: results[n]["log_loss_mean"])


def pick_threshold(conf: np.ndarray, pred: np.ndarray,
                   truth: np.ndarray) -> tuple[float, list[dict[str, float]]]:
    """Highest threshold that keeps coverage >= MIN_COVERAGE and accepted precision >= target.

    "Accepted" = acted on: confident enough and not predicted out of scope. Coverage counts
    in-domain rows only; precision also counts off-topic rows that slipped through as errors.
    """
    in_domain = truth != OUT_OF_SCOPE
    curve: list[dict[str, float]] = []
    for t in np.round(np.arange(0.20, 0.96, 0.01), 2):
        accepted = (conf >= t) & (pred != OUT_OF_SCOPE)
        if accepted.sum() == 0:
            continue
        curve.append({"threshold": float(t), "coverage": float(accepted[in_domain].mean()),
                      "accepted_precision": float((pred == truth)[accepted].mean())})
    ok = [r for r in curve if r["coverage"] >= MIN_COVERAGE
          and r["accepted_precision"] >= MIN_ACCEPTED_PRECISION]
    if not ok:
        raise ValueError(f"no threshold gives coverage >= {MIN_COVERAGE} with precision >= "
                         f"{MIN_ACCEPTED_PRECISION}; improve the model or data, not the report")
    return max(r["threshold"] for r in ok), curve


def behaviour(model: Pipeline, texts: list[str], threshold: float) -> tuple[np.ndarray, ...]:
    """Predicted label and whether the assistant would ask instead of act (as in inference)."""
    proba = model.predict_proba(texts)
    pred = model.classes_[proba.argmax(axis=1)]
    words = np.array([has_words(t) for t in texts])
    asks = (proba.max(axis=1) < threshold) | (pred == OUT_OF_SCOPE) | ~words
    return pred, asks


def plot_confusion(cm: np.ndarray, labels: list[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Intent classifier: confusion matrix (test)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    train = pd.read_csv(DATA / "splits" / "train.csv")
    val = pd.read_csv(DATA / "splits" / "val.csv")
    test = pd.read_csv(DATA / "splits" / "test.csv")
    challenge = pd.read_csv(DATA / "challenge.csv")
    ood = [x for x in (DATA / "ood.txt").read_text(encoding="utf-8").splitlines() if x.strip()]

    # 1) compare candidates by cross-validation on train, 2) select and fit on all of train
    comparison = cross_validate(train)
    for name, result in comparison.items():
        print(name, {k: round(v, 4) for k, v in result.items()})
    best = select(comparison)
    model = candidates()[best].fit(train.text, train.label)
    print("selected:", best)

    # 3) confidence threshold from validation only
    vproba = model.predict_proba(val.text)
    threshold, curve = pick_threshold(
        vproba.max(axis=1), model.classes_[vproba.argmax(axis=1)], val.label.to_numpy())
    chosen = next(r for r in curve if r["threshold"] == threshold)

    # 4) untouched test split
    tpred, tasks = behaviour(model, list(test.text), threshold)
    labels = [str(c) for c in model.classes_]
    cm = confusion_matrix(test.label, tpred, labels=labels)
    plot_confusion(cm, labels, OUT / "confusion_matrix.png")
    in_domain = test.label.to_numpy() != OUT_OF_SCOPE

    # 5) harder checks: informal in-domain phrasing, and off-topic lines never trained on
    cpred, casks = behaviour(model, list(challenge.text), threshold)
    opred, oasks = behaviour(model, ood, threshold)
    harmless = oasks | (opred == "general_conversation")

    model_path = OUT / "intent_model.joblib"
    joblib.dump(model, model_path)
    report: dict[str, Any] = {
        "selected_model": best,
        "comparison_cv": {"folds": FOLDS, "candidates": comparison},
        "threshold": {
            "value": threshold,
            "rule": f"highest threshold with validation coverage >= {MIN_COVERAGE} and "
                    f"accepted precision >= {MIN_ACCEPTED_PRECISION}",
            "validation_coverage": chosen["coverage"],
            "validation_accepted_precision": chosen["accepted_precision"],
            "curve": curve,
        },
        "test": {
            "n": int(len(test)),
            "accuracy": float(accuracy_score(test.label, tpred)),
            "macro_f1": float(f1_score(test.label, tpred, average="macro")),
            "coverage_at_threshold": float((~tasks)[in_domain].mean()),
            "fallback_rate_at_threshold": float(tasks[in_domain].mean()),
            "per_class": classification_report(test.label, tpred, output_dict=True,
                                               zero_division=0),
            "labels": labels,
            "confusion_matrix": cm.tolist(),
        },
        "challenge": {
            "n": int(len(challenge)),
            "accuracy": float(accuracy_score(challenge.label, cpred)),
            "asked_instead_of_acting": float(casks.mean()),
            "wrong_and_acted_on": int(((cpred != challenge.label.to_numpy()) & ~casks).sum()),
        },
        "off_topic_holdout": {
            "n": len(ood),
            "handled_safely": float(harmless.mean()),
            "reached_a_task": [{"text": t, "predicted": str(p)}
                               for t, p, ok in zip(ood, opred, harmless, strict=True) if not ok],
        },
        "artifact": {"model_sha256": file_sha256(model_path),
                     "preprocess_sha256": preprocess_sha256(),
                     "sklearn": sklearn.__version__},
        "environment": {"python": platform.python_version(), "seed": SEED,
                        "train_rows": int(len(train)), "val_rows": int(len(val))},
    }
    (OUT / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    t, c, o = report["test"], report["challenge"], report["off_topic_holdout"]
    print(f"threshold={threshold} val_cov={chosen['coverage']:.3f} "
          f"val_prec={chosen['accepted_precision']:.3f}")
    print(f"TEST accuracy={t['accuracy']:.4f} macro_f1={t['macro_f1']:.4f} "
          f"in-domain fallback={t['fallback_rate_at_threshold']:.3f}")
    print(f"CHALLENGE accuracy={c['accuracy']:.3f} asked={c['asked_instead_of_acting']:.3f} "
          f"wrong-and-acted={c['wrong_and_acted_on']}/{c['n']}")
    print(f"OFF-TOPIC handled safely={o['handled_safely']:.3f} of {o['n']}")


if __name__ == "__main__":
    main()
