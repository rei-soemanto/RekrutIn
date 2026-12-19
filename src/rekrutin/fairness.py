from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.pipeline import Pipeline

from rekrutin import tracking
from rekrutin.config import load_config, load_features
from rekrutin.eda import ACCENT, INK_SOFT, SURFACE, WARM, style_axes
from rekrutin.metrics import classification_metrics, predict_labels

GENDER = "Gender"
AGE = "Age"
SENSITIVE = (GENDER, AGE)
MEASURES = ("recall", "selection_rate")


@dataclass(frozen=True)
class FairnessReport:
    by_gender: pd.DataFrame
    by_age: pd.DataFrame
    gaps: dict[str, float]
    figure: Figure

    @property
    def recall_gap(self) -> float:
        return max(self.gaps["gender_recall_gap"], self.gaps["age_recall_gap"])

    @property
    def within_target(self) -> bool:
        return self.recall_gap <= load_config().fairness_gap

    def metrics(self) -> dict[str, float]:
        values = dict(self.gaps)
        for attribute, table in (("gender", self.by_gender), ("age", self.by_age)):
            for group, row in table.iterrows():
                name = _slug(str(group))
                for measure in MEASURES:
                    if not np.isnan(row[measure]):
                        values[f"{measure}_{attribute}_{name}"] = float(row[measure])
        return values


def age_groups(ages: pd.Series) -> pd.Series:
    edges = load_config().age_groups
    labels = [f"{low}-{high - 1}" for low, high in pairwise(edges)]
    groups = pd.cut(ages, bins=edges, right=False, labels=labels)
    if groups.isna().any():
        raise ValueError(f"every age must be from {edges[0]} to {edges[-1] - 1}")
    return groups.astype(str).rename("age group")


def gender_groups(genders: pd.Series) -> pd.Series:
    feature = next(item for item in load_features().features if item.name == GENDER)
    labels = {category.value: category.label for category in feature.categories}
    return genders.map(labels).rename("gender")


def group_metrics(
    y_true: pd.Series | np.ndarray, y_pred: np.ndarray, groups: pd.Series
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {"actual": np.asarray(y_true), "predicted": np.asarray(y_pred), "group": groups.to_numpy()}
    )
    rows = []
    for group, part in frame.groupby("group", sort=True):
        hired = part[part["actual"] == 1]
        rows.append(
            {
                "group": group,
                "candidates": len(part),
                "hired": len(hired),
                "recall": hired["predicted"].mean() if len(hired) else np.nan,
                "selection_rate": part["predicted"].mean(),
            }
        )
    return pd.DataFrame(rows).set_index("group")


def largest_gap(values: pd.Series) -> float:
    present = values.dropna()
    return float(present.max() - present.min()) if len(present) > 1 else 0.0


def fairness_report(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, threshold: float
) -> FairnessReport:
    predicted = predict_labels(pipeline.predict_proba(X)[:, 1], threshold)
    by_gender = group_metrics(y, predicted, gender_groups(X[GENDER]))
    by_age = group_metrics(y, predicted, age_groups(X[AGE]))
    gaps = {
        f"{attribute}_{measure}_gap": largest_gap(table[measure])
        for attribute, table in (("gender", by_gender), ("age", by_age))
        for measure in MEASURES
    }
    return FairnessReport(by_gender, by_age, gaps, fairness_figure(by_gender, by_age))


def fairness_figure(by_gender: pd.DataFrame, by_age: pd.DataFrame) -> Figure:
    figure = Figure(figsize=(9, 3.6), facecolor=SURFACE, layout="constrained")
    panels = figure.subplots(1, 2, sharey=True)
    for axes, (title, table) in zip(
        panels, (("By gender", by_gender), ("By age group", by_age)), strict=True
    ):
        positions = np.arange(len(table))
        width = 0.38
        axes.bar(positions - width / 2, table["recall"], width - 0.03, color=ACCENT, label="recall")
        axes.bar(
            positions + width / 2,
            table["selection_rate"],
            width - 0.03,
            color=WARM,
            label="selection rate",
        )
        axes.set_xticks(positions, table.index.tolist())
        axes.set_ylim(0, 1)
        style_axes(axes, title)
    panels[0].set_ylabel("Share of candidates", color=INK_SOFT)
    panels[1].legend(frameon=False, loc="upper right")
    return figure


def log_fairness(report: FairnessReport, prefix: str) -> None:
    tracking.log_metrics(report.metrics(), prefix=f"{prefix}_fairness")
    tracking.log_figures({f"{prefix}-fairness": report.figure})
    for attribute, table in (("gender", report.by_gender), ("age", report.by_age)):
        tracking.log_table(table.reset_index(), f"fairness/{prefix}-{attribute}.csv")


def compare_without_sensitive(
    all_features: Pipeline,
    without: Pipeline,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    threshold: float,
    base_run: str,
) -> pd.DataFrame:
    tracking.log_params(
        {"base_run": base_run, "dropped": ",".join(SENSITIVE), "threshold": threshold}
    )
    rows = {}
    for name, pipeline, prefix in (
        ("all features", all_features, "val_all_features"),
        ("without gender and age", without, "val"),
    ):
        scores = classification_metrics(y_val, pipeline.predict_proba(X_val)[:, 1], threshold)
        report = fairness_report(pipeline, X_val, y_val, threshold)
        tracking.log_metrics(scores, prefix=prefix)
        log_fairness(report, prefix=prefix)
        rows[name] = {
            metric: scores[metric] for metric in ("f1", "recall", "precision", "roc_auc")
        } | report.gaps
    table = pd.DataFrame(rows).T
    tracking.log_table(table.reset_index(names="model"), "fairness/comparison.csv")
    return table


def _slug(text: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in text.lower())
