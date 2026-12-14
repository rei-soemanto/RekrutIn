from itertools import pairwise
from math import floor
from pathlib import Path

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from rekrutin.config import Feature, load_features
from rekrutin.data import ValidationReport, validate

ACCENT = "#1F5F66"
WARM = "#B5602C"
NEUTRAL = "#ECE9E1"
SURFACE = "#FCFBF8"
INK = "#1C2126"
INK_SOFT = "#48505A"
LINE = "#D9D4C8"
BANDS = 5


def class_balance(df: pd.DataFrame) -> pd.DataFrame:
    target = load_features().target
    rows = df[target.name].value_counts().reindex(target.values, fill_value=0)
    return pd.DataFrame(
        {"decision": ["not hired", "hired"], "rows": rows.to_numpy(), "share": rows / len(df)}
    ).rename_axis(target.name)


def feature_summary(df: pd.DataFrame) -> pd.DataFrame:
    definitions = load_features()
    names = [feature.name for feature in definitions.features if feature.is_numeric]
    hired = df[definitions.target.name] == 1
    return pd.DataFrame(
        {
            "min": df[names].min(),
            "mean": df[names].mean(),
            "max": df[names].max(),
            "mean_not_hired": df.loc[~hired, names].mean(),
            "mean_hired": df.loc[hired, names].mean(),
            "correlation": df[names].corrwith(df[definitions.target.name]),
        }
    ).rename_axis("feature")


def category_summary(df: pd.DataFrame) -> pd.DataFrame:
    definitions = load_features()
    target = definitions.target.name
    records = []
    for feature in definitions.features:
        for category in feature.categories:
            chosen = df.loc[df[feature.name] == category.value, target]
            records.append(
                (feature.name, category.value, category.label, len(chosen), chosen.mean())
            )
    return pd.DataFrame(records, columns=["feature", "value", "label", "rows", "hire_rate"])


def class_balance_figure(df: pd.DataFrame) -> Figure:
    balance = class_balance(df)
    figure = Figure(figsize=(7, 2.4), facecolor=SURFACE, layout="constrained")
    axes = figure.subplots()
    bars = axes.barh(balance["decision"], balance["rows"], color=ACCENT, height=0.5)
    labels = [
        f"{rows:,} ({share:.0%})"
        for rows, share in zip(balance["rows"], balance["share"], strict=True)
    ]
    axes.bar_label(bars, labels=labels, padding=6, color=INK)
    axes.set_xlim(0, balance["rows"].max() * 1.2)
    axes.invert_yaxis()
    axes.set_xlabel("Candidates", color=INK_SOFT)
    _style(axes, "Candidates by hiring decision")
    return figure


def hire_rate_figure(df: pd.DataFrame) -> Figure:
    definitions = load_features()
    target = definitions.target.name
    overall = df[target].mean()
    rates = {
        feature.name: df[target].groupby(_bands(df[feature.name], feature), observed=False).mean()
        for feature in definitions.features
    }
    top = max(rate.max() for rate in rates.values())
    figure = Figure(figsize=(15, 6.4), facecolor=SURFACE, layout="constrained")
    grid = figure.subplots(2, 5, sharey=True)
    for axes, (name, rate) in zip(grid.flat, rates.items(), strict=True):
        axes.bar([str(label) for label in rate.index], rate, color=ACCENT, width=0.7)
        axes.axhline(overall, color=INK, linewidth=1, linestyle="--")
        axes.set_ylim(0, min(1, top * 1.15))
        axes.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
        _style(axes, name)
    figure.suptitle(
        f"Share of candidates hired, by feature (dashed line: all candidates, {overall:.0%})",
        color=INK,
        fontsize=13,
    )
    return figure


def correlation_figure(df: pd.DataFrame) -> Figure:
    definitions = load_features()
    correlation = df[[*definitions.names, definitions.target.name]].corr()
    figure = Figure(figsize=(9, 8), facecolor=SURFACE, layout="constrained")
    axes = figure.subplots()
    colours = LinearSegmentedColormap.from_list("correlation", [WARM, NEUTRAL, ACCENT])
    image = axes.imshow(correlation, cmap=colours, vmin=-1, vmax=1)
    positions = range(len(correlation))
    axes.set_xticks(positions, correlation.columns, rotation=45, ha="right")
    axes.set_yticks(positions, correlation.columns)
    for row in positions:
        for column in positions:
            value = round(correlation.iat[row, column], 2) + 0
            ink = SURFACE if abs(value) > 0.6 else INK
            axes.text(column, row, f"{value:.2f}", ha="center", va="center", color=ink, fontsize=8)
    figure.colorbar(image, ax=axes, shrink=0.7, label="Correlation")
    _style(axes, "Correlation between the features and the hiring decision")
    return figure


def data_report(df: pd.DataFrame, folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    figures = {
        "class-balance.png": class_balance_figure(df),
        "hire-rate-by-feature.png": hire_rate_figure(df),
        "correlation.png": correlation_figure(df),
    }
    paths = []
    for name, figure in figures.items():
        figure.savefig(folder / name, dpi=150)
        paths.append(folder / name)
    summary = folder / "summary.md"
    summary.write_text(_summary_text(df, validate(df)), encoding="utf-8", newline="\n")
    return [*paths, summary]


def _bands(values: pd.Series, feature: Feature) -> pd.Series:
    if not feature.is_numeric or feature.max - feature.min < BANDS:
        return values
    low = floor(min(feature.min, values.min()))
    high = floor(max(feature.max, values.max())) + 1
    edges = [round(low + (high - low) * step / BANDS) for step in range(BANDS + 1)]
    gap = 1 if feature.type == "integer" else 0
    labels = [f"{start}–{end - gap}" for start, end in pairwise(edges)]
    return pd.cut(values, edges, right=False, labels=labels)


def _style(axes: Axes, title: str) -> None:
    axes.set_facecolor(SURFACE)
    axes.set_title(title, color=INK, fontsize=11, loc="left")
    axes.tick_params(colors=INK_SOFT, labelsize=9, length=0)
    for side, spine in axes.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(LINE)


def _summary_text(df: pd.DataFrame, report: ValidationReport) -> str:
    balance = class_balance(df).reset_index(drop=True)
    balance["share"] = balance["share"].map("{:.1%}".format)
    numbers = feature_summary(df).round(2).reset_index()
    categories = category_summary(df)
    categories["hire_rate"] = categories["hire_rate"].map("{:.1%}".format)
    issues = "No issues found." if report.is_clean else _table(report.to_frame().fillna(""))
    sections = [
        "# Data report",
        f"{report.rows:,} rows and {report.columns} columns. No rows were removed or changed.",
        "## Validation",
        issues,
        "## Class balance",
        _table(balance),
        "## Numeric features",
        _table(numbers),
        "## Categories",
        _table(categories),
    ]
    return "\n\n".join(sections) + "\n"


def _table(df: pd.DataFrame) -> str:
    lines = [df.columns, ["---"] * df.shape[1], *df.itertuples(index=False)]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)
