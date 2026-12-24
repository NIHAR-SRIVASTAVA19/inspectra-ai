import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from ml import train_intent
from ml.artifact import ModelMismatchError
from ml.inference import ARTIFACTS, IntentClassifier, IntentPrediction
from ml.preprocess import normalize

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def clf() -> IntentClassifier:
    try:
        return IntentClassifier.load()
    except (OSError, ModelMismatchError):
        train_intent.main()  # artefact is not committed; rebuild reproducibly
        return IntentClassifier.load()


def test_normalize_masks_identifiers_and_numbers() -> None:
    assert normalize("  What is ASSET-012 temp at 10:30? ") == "what is assetid temp at num ?"
    assert normalize("Rack R-12") == "rack assetid"


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("Generate the inspection report", "report_generation"),
        ("What was the maximum exhaust temperature in the data?", "telemetry_investigation"),
        ("Give me the steps to replace a failed cooling fan", "procedure_lookup"),
        ("Have we seen this overheating on this rack before?", "historical_investigation"),
        ("Note that there is dust on the intake filter", "finding_recording"),
        ("Thanks, that was helpful", "general_conversation"),
    ],
)
def test_predicts_expected_intent(clf: IntentClassifier, text: str, label: str) -> None:
    pred = clf.predict(text)
    assert isinstance(pred, IntentPrediction)
    assert pred.label == label
    assert 0.0 <= pred.confidence <= 1.0
    assert not pred.is_fallback
    assert abs(sum(pred.probabilities.values()) - 1.0) < 0.01


def test_empty_input_falls_back(clf: IntentClassifier) -> None:
    for text in ("", "   "):
        pred = clf.predict(text)
        assert pred.is_fallback and pred.confidence == 0.0


def test_gibberish_is_low_confidence(clf: IntentClassifier) -> None:
    pred = clf.predict("asdf qwerty zxcv")
    assert pred.is_fallback


def test_threshold_comes_from_evaluation_report(clf: IntentClassifier) -> None:
    report = json.loads((ARTIFACTS / "eval_report.json").read_text(encoding="utf-8"))
    assert clf.threshold == report["threshold"]["value"]
    assert report["test"]["macro_f1"] > 0.85
    assert set(report["comparison_cv"]["candidates"]) == {
        "logistic_regression", "linear_svm_calibrated", "multinomial_nb"}


@pytest.mark.parametrize("text", ["What is the capital of France?", "???", "12345",
                                  "hjkl uiop bnm", "Give me a recipe for chocolate cake."])
def test_off_topic_and_meaningless_input_is_not_acted_on(clf: IntentClassifier,
                                                         text: str) -> None:
    assert clf.predict(text).is_fallback


@pytest.mark.parametrize("name", ["intent_model.joblib", "eval_report.json"])
def test_stale_or_swapped_artifact_is_refused(clf: IntentClassifier, tmp_path: Path,
                                              name: str) -> None:
    for file in ("intent_model.joblib", "eval_report.json"):
        shutil.copy(ARTIFACTS / file, tmp_path / file)
    if name.endswith("joblib"):
        with (tmp_path / name).open("ab") as f:
            f.write(b"x")
    else:
        report = json.loads((tmp_path / name).read_text(encoding="utf-8"))
        report["artifact"]["preprocess_sha256"] = "changed"
        (tmp_path / name).write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ModelMismatchError):
        IntentClassifier.load(tmp_path)


def test_threshold_is_never_silently_defaulted() -> None:
    conf, truth = np.array([0.9, 0.9]), np.array(["report_generation"] * 2)
    pred = np.array(["procedure_lookup"] * 2)
    with pytest.raises(ValueError, match="no threshold"):
        train_intent.pick_threshold(conf, pred, truth)
