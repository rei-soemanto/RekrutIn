import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from rekrutin.config import load_features
from rekrutin.features import CLASSIFY, PREPROCESS, build_pipeline, build_preprocessor

NAMES = load_features().names
TARGET = load_features().target.name


def test_scaler_fits_on_training_rows_only(sample_frame: pd.DataFrame) -> None:
    train = sample_frame.iloc[:150]
    pipeline = build_pipeline(LogisticRegression()).fit(train[NAMES], train[TARGET])

    scaler = pipeline.named_steps[PREPROCESS].named_transformers_["scaled"]
    numeric = [feature.name for feature in load_features().features if feature.is_numeric]
    assert scaler.mean_ == pytest.approx(train[numeric].mean().to_numpy())
    assert scaler.mean_ != pytest.approx(sample_frame[numeric].mean().to_numpy())


def test_categories_are_one_hot_encoded_and_gender_passes_through(
    sample_frame: pd.DataFrame,
) -> None:
    preprocessor = build_preprocessor().fit(sample_frame[NAMES])

    columns = preprocessor.get_feature_names_out().tolist()
    assert len(columns) == 7 + 4 + 3 + 1
    assert [name for name in columns if name.startswith("RecruitmentStrategy")] == [
        "RecruitmentStrategy_1",
        "RecruitmentStrategy_2",
        "RecruitmentStrategy_3",
    ]
    assert "RecruitmentStrategy" not in columns
    assert columns[-1] == "Gender"
    assert set(preprocessor.transform(sample_frame[NAMES])[:, -1]) == {0, 1}


def test_dropped_features_leave_the_output(sample_frame: pd.DataFrame) -> None:
    preprocessor = build_preprocessor(drop=("Gender", "Age")).fit(sample_frame[NAMES])

    columns = preprocessor.get_feature_names_out().tolist()
    assert len(columns) == 6 + 4 + 3
    assert "Gender" not in columns
    assert "Age" not in columns


def test_dropping_an_unknown_feature_is_refused() -> None:
    with pytest.raises(ValueError, match="Salary"):
        build_preprocessor(drop=("Salary",))


def test_an_unknown_category_does_not_crash(sample_frame: pd.DataFrame) -> None:
    pipeline = build_pipeline(LogisticRegression()).fit(sample_frame[NAMES], sample_frame[TARGET])
    candidate = sample_frame[NAMES].head(1).assign(RecruitmentStrategy=9, EducationLevel=7)

    probability = pipeline.predict_proba(candidate)
    encoded = pipeline.named_steps[PREPROCESS].transform(candidate)

    assert probability.shape == (1, 2)
    assert encoded[0, 7:14].tolist() == [0] * 7


def test_a_fitted_pipeline_survives_a_pickle_round_trip(sample_frame: pd.DataFrame) -> None:
    pipeline = build_pipeline(LogisticRegression()).fit(sample_frame[NAMES], sample_frame[TARGET])

    loaded = pickle.loads(pickle.dumps(pipeline))

    assert list(loaded.named_steps) == [PREPROCESS, CLASSIFY]
    assert np.array_equal(
        loaded.predict_proba(sample_frame[NAMES]), pipeline.predict_proba(sample_frame[NAMES])
    )
