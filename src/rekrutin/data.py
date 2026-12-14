from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from rekrutin.config import PROJECT_DIR, Feature, load_features

RAW_PATH = PROJECT_DIR / "data" / "raw" / "recruitment_data.csv"


@dataclass(frozen=True)
class Issue:
    check: str
    column: str | None
    message: str
    rows: tuple[int, ...] = ()


@dataclass(frozen=True)
class ValidationReport:
    rows: int
    columns: int
    issues: tuple[Issue, ...]

    @property
    def is_clean(self) -> bool:
        return not self.issues

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [(issue.check, issue.column, len(issue.rows), issue.message) for issue in self.issues],
            columns=["check", "column", "rows", "message"],
        )


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def validate(df: pd.DataFrame) -> ValidationReport:
    definitions = load_features()
    target = definitions.target
    issues = _column_issues(df, [*definitions.names, target.name])
    for feature in definitions.features:
        if feature.name in df:
            issues += _value_issues(df[feature.name], feature)
    if target.name in df:
        issues += _category_issues(df[target.name], target.values)
    issues += _issue("duplicate rows", None, "repeat an earlier row", df.duplicated())
    return ValidationReport(rows=len(df), columns=df.shape[1], issues=tuple(issues))


def _column_issues(df: pd.DataFrame, expected: list[str]) -> list[Issue]:
    missing = [
        Issue("missing column", name, f"{name} is not in the data")
        for name in expected
        if name not in df
    ]
    unexpected = [
        Issue("unexpected column", str(name), f"{name} is not a defined feature")
        for name in df.columns
        if name not in expected
    ]
    return missing + unexpected


def _value_issues(values: pd.Series, feature: Feature) -> list[Issue]:
    if not feature.is_numeric:
        return _category_issues(values, feature.values)
    numbers, issues = _typed_numbers(values, whole=feature.type == "integer")
    outside = numbers.notna() & ~numbers.between(feature.min, feature.max)
    message = f"outside {feature.min:g} to {feature.max:g}"
    return issues + _issue("out of range", feature.name, message, outside)


def _category_issues(values: pd.Series, allowed: list[int]) -> list[Issue]:
    numbers, issues = _typed_numbers(values, whole=True)
    unknown = numbers.notna() & ~numbers.isin(allowed)
    message = f"not one of {', '.join(map(str, allowed))}"
    return issues + _issue("unknown category", str(values.name), message, unknown)


def _typed_numbers(values: pd.Series, whole: bool) -> tuple[pd.Series, list[Issue]]:
    name = str(values.name)
    missing = values.isna()
    numbers = pd.to_numeric(values, errors="coerce").astype(float)
    wrong_type = numbers.isna() & ~missing
    if whole:
        wrong_type |= numbers.notna() & (numbers % 1 != 0)
    kind = "a whole number" if whole else "a number"
    issues = _issue("missing values", name, "no value", missing)
    issues += _issue("wrong type", name, f"not {kind}", wrong_type)
    return numbers.mask(wrong_type), issues


def _issue(check: str, column: str | None, message: str, mask: pd.Series) -> list[Issue]:
    rows = tuple(int(position) for position in mask.to_numpy().nonzero()[0])
    return [Issue(check, column, message, rows)] if rows else []
