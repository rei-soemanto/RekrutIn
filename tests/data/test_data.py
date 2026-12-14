import hashlib

import pandas as pd
import pytest

from rekrutin.config import PROJECT_DIR, load_features
from rekrutin.data import RAW_PATH, load_raw, validate


def test_dataset_has_the_documented_size_and_columns() -> None:
    definitions = load_features()
    df = load_raw()

    assert df.shape == (1500, 11)
    assert list(df.columns) == [*definitions.names, definitions.target.name]


def test_dataset_file_is_the_one_described_in_the_readme() -> None:
    digest = hashlib.sha256(RAW_PATH.read_bytes()).hexdigest()

    assert digest in (PROJECT_DIR / "data" / "README.md").read_text(encoding="utf-8")


def test_only_the_known_distances_are_outside_the_documented_ranges() -> None:
    report = validate(load_raw())

    assert [(issue.check, issue.column, len(issue.rows)) for issue in report.issues] == [
        ("out of range", "DistanceFromCompany", 34)
    ]


def test_clean_rows_have_no_issues(sample_frame: pd.DataFrame) -> None:
    report = validate(sample_frame)

    assert report.is_clean
    assert report.to_frame().empty


@pytest.mark.parametrize(
    ("column", "value", "check"),
    [
        ("Age", None, "missing values"),
        ("Age", 19, "out of range"),
        ("Age", 30.5, "wrong type"),
        ("SkillScore", "high", "wrong type"),
        ("InterviewScore", 101, "out of range"),
        ("DistanceFromCompany", float("inf"), "out of range"),
        ("EducationLevel", 5, "unknown category"),
        ("Gender", 2, "unknown category"),
        ("HiringDecision", 3, "unknown category"),
    ],
)
def test_a_bad_value_is_reported_once_with_its_row(
    sample_frame: pd.DataFrame, column: str, value: object, check: str
) -> None:
    sample_frame[column] = sample_frame[column].astype(object)
    sample_frame.loc[4, column] = value

    issues = validate(sample_frame).issues

    assert [(issue.check, issue.column, issue.rows) for issue in issues] == [(check, column, (4,))]


def test_missing_and_unexpected_columns_are_reported(sample_frame: pd.DataFrame) -> None:
    report = validate(sample_frame.rename(columns={"Age": "Years"}))

    assert [(issue.check, issue.column) for issue in report.issues] == [
        ("missing column", "Age"),
        ("unexpected column", "Years"),
    ]


def test_duplicate_rows_are_reported(sample_frame: pd.DataFrame) -> None:
    repeated = pd.concat([sample_frame, sample_frame.iloc[[0]]], ignore_index=True)

    issues = validate(repeated).issues

    assert [(issue.check, issue.rows) for issue in issues] == [
        ("duplicate rows", (len(sample_frame),))
    ]


def test_validation_does_not_change_the_data(sample_frame: pd.DataFrame) -> None:
    before = sample_frame.copy()

    validate(sample_frame)

    pd.testing.assert_frame_equal(sample_frame, before)
