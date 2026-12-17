import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from rekrutin.features import build_pipeline
from rekrutin.tuning import TrainedModel, cross_validated


def majority_baseline() -> Pipeline:
    return build_pipeline(DummyClassifier(strategy="most_frequent"))


def train_majority_baseline(X: pd.DataFrame, y: pd.Series, n_jobs: int = -1) -> TrainedModel:
    return cross_validated("majority", "default", majority_baseline(), X, y, n_jobs=n_jobs)
