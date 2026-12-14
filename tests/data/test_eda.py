from pathlib import Path

import pandas as pd
import pytest

from rekrutin.data import load_raw
from rekrutin.eda import (
    category_summary,
    class_balance,
    data_report,
    feature_summary,
    hire_rate_figure,
)


def test_class_balance_counts_both_decisions(sample_frame: pd.DataFrame) -> None:
    balance = class_balance(sample_frame)

    assert balance["rows"].tolist() == [140, 60]
    assert balance["share"].tolist() == pytest.approx([0.7, 0.3])


def test_class_balance_keeps_a_decision_with_no_rows(sample_frame: pd.DataFrame) -> None:
    balance = class_balance(sample_frame[sample_frame["HiringDecision"] == 0])

    assert balance["rows"].tolist() == [140, 0]


def test_feature_summary_separates_hired_from_not_hired(sample_frame: pd.DataFrame) -> None:
    summary = feature_summary(sample_frame)
    hired = sample_frame[sample_frame["HiringDecision"] == 1]

    assert summary.loc["SkillScore", "mean_hired"] == hired["SkillScore"].mean()
    assert "RecruitmentStrategy" not in summary.index


def test_category_summary_covers_every_row_of_each_feature(sample_frame: pd.DataFrame) -> None:
    summary = category_summary(sample_frame)

    assert summary.groupby("feature")["rows"].sum().tolist() == [len(sample_frame)] * 3
    assert summary["hire_rate"].between(0, 1).all()


def test_hire_rate_chart_has_one_panel_per_feature() -> None:
    figure = hire_rate_figure(load_raw())
    panels = {axes.get_title(loc="left"): axes for axes in figure.axes}

    assert len(panels) == 10
    assert [label.get_text() for label in panels["DistanceFromCompany"].get_xticklabels()] == [
        "1–11",
        "11–21",
        "21–31",
        "31–41",
        "41–51",
    ]


def test_data_report_writes_the_charts_and_the_summary(
    sample_frame: pd.DataFrame, tmp_path: Path
) -> None:
    paths = data_report(sample_frame, tmp_path / "report")

    assert [path.name for path in paths] == [
        "class-balance.png",
        "hire-rate-by-feature.png",
        "correlation.png",
        "summary.md",
    ]
    assert all(path.stat().st_size > 0 for path in paths)
    assert "No issues found." in paths[-1].read_text(encoding="utf-8")
