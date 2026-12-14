import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from rekrutin.config import (
    PROJECT_DIR,
    Feature,
    SharedModel,
    SplitRatios,
    load_config,
    load_features,
)

RAW_PATH = PROJECT_DIR / "data" / "raw" / "recruitment_data.csv"
SPLIT_PATH = PROJECT_DIR / "data" / "splits" / "split.json"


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


class Split(SharedModel):
    seed: int
    ratios: SplitRatios
    data_hash: str
    hired_share: dict[str, float]
    train: list[int]
    validation: list[int]
    test: list[int]

    def to_frame(self) -> pd.DataFrame:
        parts = {"train": self.train, "validation": self.validation, "test": self.test}
        return pd.DataFrame(
            [(name, len(rows), self.hired_share[name]) for name, rows in parts.items()],
            columns=["part", "rows", "hired_share"],
        )


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def file_hash(path: Path = RAW_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_split(df: pd.DataFrame, seed: int, data_hash: str) -> Split:
    ratios = load_config().split
    decisions = df[load_features().target.name].reset_index(drop=True)
    validation_size = round(len(df) * ratios.validation)
    test_size = round(len(df) * ratios.test)
    train, held_out = train_test_split(
        decisions, test_size=validation_size + test_size, stratify=decisions, random_state=seed
    )
    validation, test = train_test_split(
        held_out, test_size=test_size, stratify=held_out, random_state=seed
    )
    parts = {"train": train, "validation": validation, "test": test}
    return Split(
        seed=seed,
        ratios=ratios,
        data_hash=data_hash,
        hired_share={name: round(float(part.mean()), 4) for name, part in parts.items()},
        **{name: sorted(part.index.tolist()) for name, part in parts.items()},
    )


def save_split(split: Split, path: Path = SPLIT_PATH) -> None:
    fields = split.model_dump(by_alias=True)
    lines = [f"  {json.dumps(name)}: {json.dumps(value)}" for name, value in fields.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as file:
        file.write("{\n" + ",\n".join(lines) + "\n}\n")


def load_split(path: Path = SPLIT_PATH, data_path: Path = RAW_PATH) -> Split:
    split = Split.model_validate_json(path.read_text(encoding="utf-8"))
    if split.data_hash != file_hash(data_path):
        raise ValueError(f"{path.name} was made from a different version of {data_path.name}")
    return split


def X_y(df: pd.DataFrame, rows: list[int]) -> tuple[pd.DataFrame, pd.Series]:
    definitions = load_features()
    chosen = df.iloc[rows]
    return chosen[definitions.names], chosen[definitions.target.name]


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
