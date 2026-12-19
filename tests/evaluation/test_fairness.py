import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from sklearn.pipeline import Pipeline

from rekrutin.config import load_config, load_features
from rekrutin.fairness import age_groups, fairness_report, group_metrics, largest_gap

NAMES = load_features().names
TARGET = load_features().target.name


def test_age_groups_include_the_lower_edge_and_exclude_the_upper_one() -> None:
    groups = age_groups(pd.Series([20, 29, 30, 39, 40, 50]))

    assert groups.tolist() == ["20-29", "20-29", "30-39", "30-39", "40-50", "40-50"]


def test_an_age_outside_the_groups_is_refused() -> None:
    with pytest.raises(ValueError, match="every age"):
        age_groups(pd.Series([19, 30]))


def test_group_metrics_count_recall_and_selection_rate_per_group() -> None:
    y_true = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    y_pred = np.array([1, 0, 1, 0, 1, 0, 0, 0])
    groups = pd.Series(["a", "a", "a", "a", "b", "b", "b", "b"])

    table = group_metrics(y_true, y_pred, groups)

    assert table.loc["a"].to_dict() == {
        "candidates": 4,
        "hired": 2,
        "recall": 0.5,
        "selection_rate": 0.5,
    }
    assert table.loc["b", "recall"] == 1.0
    assert table.loc["b", "selection_rate"] == 0.25


def test_a_group_without_hired_candidates_has_no_recall_and_no_gap() -> None:
    table = group_metrics(np.array([1, 0, 0]), np.array([1, 0, 1]), pd.Series(["a", "b", "b"]))

    assert np.isnan(table.loc["b", "recall"])
    assert largest_gap(table["recall"]) == 0
    assert largest_gap(table["selection_rate"]) == 0.5


def test_the_report_groups_by_gender_and_age_and_reports_every_gap(
    trained_pipeline: Pipeline, sample_frame: pd.DataFrame
) -> None:
    X, y = sample_frame[NAMES], sample_frame[TARGET]

    report = fairness_report(trained_pipeline, X, y, load_config().threshold)

    assert report.by_gender.index.tolist() == ["Female", "Male"]
    assert report.by_age.index.tolist() == ["20-29", "30-39", "40-50"]
    assert report.by_gender["candidates"].sum() == len(X)
    assert set(report.gaps) == {
        "gender_recall_gap",
        "gender_selection_rate_gap",
        "age_recall_gap",
        "age_selection_rate_gap",
    }
    assert report.recall_gap == max(report.gaps["gender_recall_gap"], report.gaps["age_recall_gap"])
    assert report.within_target == (report.recall_gap <= load_config().fairness_gap)
    assert isinstance(report.figure, Figure)
    assert {"recall_gender_female", "selection_rate_age_40_50"} <= set(report.metrics())
