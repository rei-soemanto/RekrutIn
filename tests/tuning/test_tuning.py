import mlflow
import numpy as np
import pandas as pd
import pytest

from rekrutin import tracking
from rekrutin.config import load_config
from rekrutin.features import CLASSIFY
from rekrutin.tuning import (
    MODEL_NAMES,
    comparison,
    log_run,
    make_estimator,
    param_grid,
    top_models,
    tune,
)

from .conftest import NAMES, TINY_GRIDS


def test_every_model_has_a_grid_in_the_config() -> None:
    assert set(load_config().grids) == set(MODEL_NAMES)


def test_grids_come_from_the_config_with_the_step_prefix() -> None:
    grid = param_grid("tree")

    assert grid == {
        f"{CLASSIFY}__{key}": values for key, values in load_config().grids["tree"].items()
    }


def test_an_unknown_model_is_refused() -> None:
    with pytest.raises(ValueError, match="knn"):
        make_estimator("knn")


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_tuning_returns_a_fitted_pipeline_and_its_cross_validation_scores(
    name: str, parts: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]
) -> None:
    X_train, y_train, X_val, _ = parts

    model = tune(name, X_train, y_train, grid=TINY_GRIDS[name], n_jobs=1)

    assert model.variant == "default"
    assert set(model.params) == set(TINY_GRIDS[name])
    assert model.candidates == int(np.prod([len(values) for values in TINY_GRIDS[name].values()]))
    assert 0 <= model.cv_metrics["f1"] <= 1
    assert model.cv_metrics["f1_std"] >= 0
    assert model.pipeline.predict_proba(X_val).shape == (len(X_val), 2)


def test_tuning_is_reproducible(
    parts: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
) -> None:
    X_train, y_train, X_val, _ = parts

    first = tune("forest", X_train, y_train, grid=TINY_GRIDS["forest"], n_jobs=1)
    second = tune("forest", X_train, y_train, grid=TINY_GRIDS["forest"], n_jobs=1)

    assert first.cv_metrics == second.cv_metrics
    assert np.array_equal(first.pipeline.predict_proba(X_val), second.pipeline.predict_proba(X_val))


def test_a_run_logs_settings_scores_charts_and_the_model(
    connected: None, parts: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]
) -> None:
    X_train, y_train, X_val, y_val = parts
    model = tune("tree", X_train, y_train, grid=TINY_GRIDS["tree"], n_jobs=1)

    with tracking.start_run("tune", "tree", "default", owner="Rei"):
        result = log_run(model, X_train, X_val, y_val)

    run = mlflow.get_run(result.run_id)
    assert result.run_name == "tune-tree-default"
    assert run.data.params["model"] == "tree"
    assert run.data.params["threshold"] == "0.5"
    assert run.data.params["max_depth"] == str(model.params["max_depth"])
    assert set(run.data.params["features"].split(",")) == set(NAMES)
    assert {"cv_f1", "cv_f1_std", "val_f1", "val_recall", "val_roc_auc"} <= set(run.data.metrics)
    assert run.data.metrics["val_f1"] == pytest.approx(result.validation.metrics["f1"])
    charts = [item.path for item in mlflow.MlflowClient().list_artifacts(result.run_id, "charts")]
    assert "charts/val-confusion-matrix.png" in charts
    assert mlflow.sklearn.load_model(f"runs:/{result.run_id}/model").predict(X_val).shape == (
        len(X_val),
    )


def test_a_run_needs_an_open_mlflow_run(
    parts: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
) -> None:
    X_train, y_train, X_val, y_val = parts
    model = tune("tree", X_train, y_train, grid=TINY_GRIDS["tree"], n_jobs=1)

    with pytest.raises(RuntimeError, match="start_run"):
        log_run(model, X_train, X_val, y_val)


def test_the_comparison_ranks_runs_and_top_models_are_different_models(
    connected: None, parts: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]
) -> None:
    X_train, y_train, X_val, y_val = parts
    results = []
    for name, variant in [("tree", None), ("tree", "balanced"), ("logistic", None)]:
        model = tune(name, X_train, y_train, class_weight=variant, grid=TINY_GRIDS[name], n_jobs=1)
        with tracking.start_run("tune", name, variant or "default", owner="Rei"):
            results.append(log_run(model, X_train, X_val, y_val))

    table = comparison(results)
    best_two = top_models(results)

    assert table["val_f1"].is_monotonic_decreasing
    assert len(table) == 3
    assert len({result.model.name for result in best_two}) == 2
    assert best_two[0].validation.metrics["f1"] == table["val_f1"].iloc[0]
