import mlflow
import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from rekrutin import tracking
from rekrutin.config import load_config
from rekrutin.features import CLASSIFY
from rekrutin.tuning import (
    log_run,
    log_threshold_run,
    make_estimator,
    param_grid,
    threshold_for,
    tune,
)

from .conftest import TINY_GRIDS


def test_a_balanced_run_does_not_also_tune_the_class_weight() -> None:
    assert f"{CLASSIFY}__class_weight" in param_grid("logistic")
    assert f"{CLASSIFY}__class_weight" not in param_grid("logistic", "balanced")


def test_balanced_xgboost_weighs_the_hired_class_by_the_class_ratio() -> None:
    y = pd.Series([0] * 7 + [1] * 3)

    estimator = make_estimator("xgboost", "balanced", y)

    assert isinstance(estimator, XGBClassifier)
    assert estimator.scale_pos_weight == pytest.approx(7 / 3)


def test_the_threshold_with_the_best_f1_is_chosen() -> None:
    y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    y_prob = np.array([0.9, 0.7, 0.4, 0.6, 0.3, 0.2, 0.1, 0.05])

    assert threshold_for(y_true, y_prob) == 0.4


def test_tied_thresholds_keep_the_one_nearest_the_default() -> None:
    y_true = np.array([1, 0])
    y_prob = np.array([0.8, 0.2])

    assert threshold_for(y_true, y_prob) == load_config().threshold


def test_a_threshold_run_logs_both_thresholds(
    connected: None, parts: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]
) -> None:
    X_train, y_train, X_val, y_val = parts
    model = tune("logistic", X_train, y_train, grid=TINY_GRIDS["logistic"], n_jobs=1)
    with tracking.start_run("tune", "logistic", "default", owner="Rei"):
        base = log_run(model, X_train, X_val, y_val)

    with tracking.start_run("threshold", "logistic", "tuned", owner="Rei"):
        tuned = log_threshold_run(base, X_train, X_val, y_val)

    run = mlflow.get_run(tuned.run_id)
    assert run.data.params["base_run"] == "tune-logistic-default"
    assert float(run.data.params["threshold"]) == tuned.threshold
    assert {"val_default_f1", "val_default_recall", "val_f1", "val_recall"} <= set(run.data.metrics)
    assert run.data.metrics["val_f1"] >= run.data.metrics["val_default_f1"]
