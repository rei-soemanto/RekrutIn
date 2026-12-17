from dataclasses import dataclass

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from rekrutin.config import load_config
from rekrutin.eda import ACCENT, INK, INK_SOFT, LINE, NEUTRAL, SURFACE, style_axes
from rekrutin.features import CLASSIFY, PREPROCESS

CLASS_NAMES = ["not hired", "hired"]
IMPORTANCE_REPEATS = 5

SCORERS = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
}


@dataclass(frozen=True)
class Evaluation:
    metrics: dict[str, float]
    report: str
    figures: dict[str, Figure]


def predict_labels(y_prob: np.ndarray, threshold: float) -> np.ndarray:
    return (np.asarray(y_prob) >= threshold).astype(int)


def classification_metrics(
    y_true: pd.Series | np.ndarray, y_prob: np.ndarray, threshold: float
) -> dict[str, float]:
    y_pred = predict_labels(y_prob, threshold)
    negatives, false_positives, false_negatives, positives = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()
    both_classes = len(np.unique(y_true)) == 2
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if both_classes else float("nan"),
        "true_positives": int(positives),
        "false_positives": int(false_positives),
        "true_negatives": int(negatives),
        "false_negatives": int(false_negatives),
    }


def classification_report_text(
    y_true: pd.Series | np.ndarray, y_prob: np.ndarray, threshold: float
) -> str:
    return classification_report(
        y_true,
        predict_labels(y_prob, threshold),
        labels=[0, 1],
        target_names=CLASS_NAMES,
        digits=3,
        zero_division=0,
    )


def confusion_matrix_figure(
    y_true: pd.Series | np.ndarray, y_prob: np.ndarray, threshold: float
) -> Figure:
    counts = confusion_matrix(y_true, predict_labels(y_prob, threshold), labels=[0, 1])
    figure = Figure(figsize=(5, 4.2), facecolor=SURFACE, layout="constrained")
    axes = figure.subplots()
    colours = LinearSegmentedColormap.from_list("counts", [NEUTRAL, ACCENT])
    axes.imshow(counts, cmap=colours, vmin=0, vmax=max(counts.max(), 1))
    for row in range(2):
        for column in range(2):
            value = counts[row, column]
            ink = SURFACE if value > counts.max() * 0.6 else INK
            axes.text(column, row, f"{value:,}", ha="center", va="center", color=ink, fontsize=14)
    axes.set_xticks([0, 1], [f"predicted {name}" for name in CLASS_NAMES])
    axes.set_yticks([0, 1], [f"actually {name}" for name in CLASS_NAMES])
    style_axes(axes, f"Confusion matrix at threshold {threshold:.2f}")
    axes.spines["bottom"].set_visible(False)
    return figure


def roc_curve_figure(y_true: pd.Series | np.ndarray, y_prob: np.ndarray) -> Figure:
    false_rate, true_rate, _ = roc_curve(y_true, y_prob)
    area = roc_auc_score(y_true, y_prob)
    figure = Figure(figsize=(5, 4.6), facecolor=SURFACE, layout="constrained")
    axes = figure.subplots()
    axes.plot([0, 1], [0, 1], color=LINE, linestyle="--", linewidth=1)
    axes.plot(false_rate, true_rate, color=ACCENT, linewidth=2)
    axes.set_xlim(0, 1)
    axes.set_ylim(0, 1.01)
    axes.set_aspect("equal")
    axes.set_xlabel("Share of not-hired candidates predicted hired", color=INK_SOFT)
    axes.set_ylabel("Share of hired candidates found", color=INK_SOFT)
    style_axes(axes, f"ROC curve (area {area:.3f}; dashed line: guessing)")
    return figure


def feature_importance(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> pd.Series:
    classifier = pipeline.named_steps[CLASSIFY]
    names = pipeline.named_steps[PREPROCESS].get_feature_names_out()
    if isinstance(classifier, DummyClassifier):
        return pd.Series(0.0, index=X.columns, name="no importance")
    if hasattr(classifier, "feature_importances_"):
        values = classifier.feature_importances_
        return pd.Series(values, index=names, name="importance in the trees")
    if getattr(classifier, "kernel", "linear") == "linear" and hasattr(classifier, "coef_"):
        values = np.abs(np.ravel(classifier.coef_))
        return pd.Series(values, index=names, name="size of the coefficient")
    result = permutation_importance(
        pipeline,
        X,
        y,
        scoring="roc_auc",
        n_repeats=IMPORTANCE_REPEATS,
        random_state=load_config().seed,
    )
    return pd.Series(result.importances_mean, index=X.columns, name="drop in ROC-AUC")


def feature_importance_figure(importance: pd.Series) -> Figure:
    ordered = importance.sort_values()
    figure = Figure(figsize=(7, 0.32 * len(ordered) + 1.2), facecolor=SURFACE, layout="constrained")
    axes = figure.subplots()
    axes.barh(ordered.index, ordered.to_numpy(), color=ACCENT, height=0.6)
    axes.set_xlabel(str(importance.name).capitalize(), color=INK_SOFT)
    style_axes(axes, "Feature importance")
    return figure


def evaluate(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, threshold: float) -> Evaluation:
    y_prob = pipeline.predict_proba(X)[:, 1]
    figures = {
        "confusion-matrix": confusion_matrix_figure(y, y_prob, threshold),
        "roc-curve": roc_curve_figure(y, y_prob),
    }
    importance = feature_importance(pipeline, X, y)
    if importance.any():
        figures["feature-importance"] = feature_importance_figure(importance)
    return Evaluation(
        metrics=classification_metrics(y, y_prob, threshold),
        report=classification_report_text(y, y_prob, threshold),
        figures=figures,
    )
