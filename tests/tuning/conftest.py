import pandas as pd
import pytest

from rekrutin.config import load_features

NAMES = load_features().names
TARGET = load_features().target.name
TINY_GRIDS = {
    "logistic": {"C": [0.1, 1.0]},
    "tree": {"max_depth": [2, 4]},
    "forest": {"n_estimators": [10], "max_depth": [3]},
    "xgboost": {"n_estimators": [10], "max_depth": [2]},
    "svm": {"C": [1.0], "kernel": ["linear"]},
}


@pytest.fixture
def parts(sample_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    train, validation = sample_frame.iloc[:140], sample_frame.iloc[140:]
    return train[NAMES], train[TARGET], validation[NAMES], validation[TARGET]
