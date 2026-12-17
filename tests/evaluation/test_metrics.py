import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from rekrutin.config import load_features
from rekrutin.features import build_pipeline
from rekrutin.metrics import (
    classification_metrics,
    classification_report_text,
    confusion_matrix_figure,
    evaluate,
    feature_importance,
    predict_labels,
    roc_curve_figure,
)

NAMES = load_features().names
TARGET = load_features().target.name

Y_TRUE = np.array([1, 1, 1, 0, 0, 0, 0, 0])
Y_PROB = np.array([0.9, 0.7, 0.4, 0.6, 0.3, 0.2, 0.1, 0.05])


def test_a_probability_equal_to_the_threshold_counts_as_hired() -> None:
    assert predict_labels(np.array([0.49, 0.5, 0.51]), 0.5).tolist() == [0, 1, 1]


def test_metrics_match_a_hand_count() -> None:
    metrics = classification_metrics(Y_TRUE, Y_PROB, 0.5)

    assert metrics["true_positives"] == 2
    assert metrics["false_positives"] == 1
    assert metrics["true_negatives"] == 4
    assert metrics["false_negatives"] == 1
    assert metrics["accuracy"] == pytest.approx(6 / 8)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["f1"] == pytest.approx(2 / 3)
    assert metrics["roc_auc"] == pytest.approx(14 / 15)


def test_the_threshold_changes_the_labels_but_not_the_roc_auc() -> None:
    low = classification_metrics(Y_TRUE, Y_PROB, 0.35)
    high = classification_metrics(Y_TRUE, Y_PROB, 0.5)

    assert low["recall"] == 1.0
    assert low["false_positives"] == 1
    assert low["roc_auc"] == high["roc_auc"]


def test_high_accuracy_can_hide_a_recall_of_zero() -> None:
    y_true = np.array([0] * 9 + [1])
    metrics = classification_metrics(y_true, np.zeros(10), 0.5)

    assert metrics["accuracy"] == pytest.approx(0.9)
    assert metrics["recall"] == 0.0
    assert metrics["precision"] == 0.0
    assert metrics["f1"] == 0.0
    assert metrics["roc_auc"] == pytest.approx(0.5)


def test_roc_auc_is_missing_when_only_one_class_is_present() -> None:
    assert np.isnan(classification_metrics(np.zeros(4), np.full(4, 0.2), 0.5)["roc_auc"])


def test_the_report_names_both_classes() -> None:
    report = classification_report_text(Y_TRUE, Y_PROB, 0.5)

    assert "not hired" in report
    assert "hired" in report.replace("not hired", "")


def test_charts_are_figures() -> None:
    assert isinstance(confusion_matrix_figure(Y_TRUE, Y_PROB, 0.5), Figure)
    assert isinstance(roc_curve_figure(Y_TRUE, Y_PROB), Figure)


@pytest.mark.parametrize(
    ("estimator", "kind", "count"),
    [
        (LogisticRegression(), "size of the coefficient", 15),
        (DecisionTreeClassifier(max_depth=3, random_state=0), "importance in the trees", 15),
        (SVC(probability=True, random_state=0), "drop in ROC-AUC", 10),
    ],
)
def test_feature_importance_suits_the_model(
    sample_frame: pd.DataFrame, estimator: object, kind: str, count: int
) -> None:
    pipeline = build_pipeline(estimator).fit(sample_frame[NAMES], sample_frame[TARGET])

    importance = feature_importance(pipeline, sample_frame[NAMES], sample_frame[TARGET])

    assert importance.name == kind
    assert len(importance) == count
    assert importance.max() > 0


def test_evaluate_returns_metrics_a_report_and_charts(sample_frame: pd.DataFrame) -> None:
    pipeline = build_pipeline(LogisticRegression()).fit(sample_frame[NAMES], sample_frame[TARGET])

    evaluation = evaluate(pipeline, sample_frame[NAMES], sample_frame[TARGET], 0.5)

    assert evaluation.metrics["f1"] > 0.5
    assert "precision" in evaluation.report
    assert set(evaluation.figures) == {"confusion-matrix", "roc-curve", "feature-importance"}


def test_a_baseline_has_no_importance_chart(sample_frame: pd.DataFrame) -> None:
    pipeline = build_pipeline(DummyClassifier()).fit(sample_frame[NAMES], sample_frame[TARGET])

    evaluation = evaluate(pipeline, sample_frame[NAMES], sample_frame[TARGET], 0.5)

    assert set(evaluation.figures) == {"confusion-matrix", "roc-curve"}
    assert evaluation.metrics["recall"] == 0.0
