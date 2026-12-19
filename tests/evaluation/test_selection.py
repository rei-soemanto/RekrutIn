import mlflow
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from rekrutin import tracking
from rekrutin.baselines import majority_baseline
from rekrutin.config import load_config, load_features
from rekrutin.features import CLASSIFY
from rekrutin.selection import (
    candidate_runs,
    evaluate_on_test,
    evaluation_checks,
    log_selection,
    retrain,
    select_best,
)
from rekrutin.tuning import log_run, tune

NAMES = load_features().names
TARGET = load_features().target.name
MARGIN = load_config().simpler_model_margin


def run(name: str, model: str, f1: float, auc: float = 0.9, **params: str) -> dict:
    return {
        "run": name,
        "run_id": f"id-{name}",
        "model": model,
        "variant": "default",
        "threshold": 0.5,
        "val_f1": f1,
        "val_roc_auc": auc,
    } | {f"params.{key}": value for key, value in params.items()}


FOREST = {"n_estimators": "200", "max_depth": "None", "max_features": "0.5"}
XGBOOST = {"n_estimators": "400", "learning_rate": "0.1", "max_depth": "6", "subsample": "1.0"}
TREE = {"max_depth": "5", "min_samples_leaf": "10", "criterion": "gini"}


@pytest.fixture
def parts(sample_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    train, held_out = sample_frame.iloc[:140], sample_frame.iloc[140:]
    return train[NAMES], train[TARGET], held_out[NAMES], held_out[TARGET]


def test_the_highest_validation_f1_wins() -> None:
    runs = pd.DataFrame(
        [run("tune-tree-default", "tree", 0.80, **TREE), run("b", "forest", 0.90, **FOREST)]
    )

    candidate = select_best(runs)

    assert candidate.run_name == "b"
    assert "highest validation F1" in candidate.reason


def test_roc_auc_breaks_a_tie() -> None:
    runs = pd.DataFrame(
        [run("a", "forest", 0.85, 0.90, **FOREST), run("b", "forest", 0.85, 0.95, **FOREST)]
    )

    candidate = select_best(runs)

    assert candidate.run_name == "b"
    assert "broke the tie" in candidate.reason


def test_a_simpler_model_within_the_margin_is_preferred() -> None:
    runs = pd.DataFrame(
        [
            run("tune-xgboost-default", "xgboost", 0.88, **XGBOOST),
            run("tune-forest-default", "forest", 0.88 - MARGIN / 2, **FOREST),
            run("tune-tree-default", "tree", 0.88 - MARGIN * 2, **TREE),
        ]
    )

    candidate = select_best(runs)

    assert candidate.run_name == "tune-forest-default"
    assert "simpler" in candidate.reason
    assert "tune-xgboost-default" in candidate.reason


def test_logged_parameters_turn_back_into_grid_values() -> None:
    candidate = select_best(pd.DataFrame([run("a", "forest", 0.9, **FOREST)]))

    assert candidate.params == {"n_estimators": 200, "max_depth": None, "max_features": 0.5}


def test_a_logged_value_outside_the_grid_is_refused() -> None:
    runs = pd.DataFrame([run("a", "forest", 0.9, **(FOREST | {"n_estimators": "7"}))])

    with pytest.raises(ValueError, match="n_estimators"):
        select_best(runs)


def test_the_candidate_is_found_in_mlflow_and_retrained_with_its_settings(
    connected: None, parts: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]
) -> None:
    X_train, y_train, X_val, y_val = parts
    model = tune("tree", X_train, y_train, grid={"max_depth": [3, 5]}, n_jobs=1)
    with tracking.start_run("tune", "tree", "default", owner="Rei"):
        logged = log_run(model, X_train, X_val, y_val)

    runs = candidate_runs([logged.run_id])
    candidate = select_best(
        runs.assign(**{"params.min_samples_leaf": "1", "params.criterion": "gini"})
    )
    retrained = retrain(candidate, X_train, y_train)

    assert runs["run"].tolist() == ["tune-tree-default"]
    with pytest.raises(ValueError, match="no tuning"):
        candidate_runs(["unknown"])
    assert candidate.run_id == logged.run_id
    assert candidate.val_f1 == pytest.approx(logged.validation.metrics["f1"])
    classifier = retrained.named_steps[CLASSIFY]
    assert isinstance(classifier, DecisionTreeClassifier)
    assert classifier.max_depth == model.params["max_depth"]
    assert retrained.predict_proba(X_val).tolist() == model.pipeline.predict_proba(X_val).tolist()


def test_retraining_can_leave_out_features(
    parts: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
) -> None:
    X_train, y_train, _, _ = parts
    candidate = select_best(pd.DataFrame([run("a", "tree", 0.9, **TREE)]))

    retrained = retrain(candidate, X_train, y_train, drop=("Gender", "Age"))

    names = retrained[:-1].get_feature_names_out().tolist()
    assert "Gender" not in names and "Age" not in names


def test_the_selection_run_logs_the_candidates_and_the_reason(connected: None) -> None:
    runs = pd.DataFrame([run("a", "forest", 0.9, **FOREST)])
    candidate = select_best(runs)

    with tracking.start_run("select", "forest", "final", owner="Rei") as active:
        log_selection(candidate, runs)

    logged = mlflow.get_run(active.info.run_id)
    artifacts = {
        item.path for item in mlflow.MlflowClient().list_artifacts(active.info.run_id, "selection")
    }
    assert logged.data.params["selected_run"] == "a"
    assert logged.data.params["n_estimators"] == "200"
    assert logged.data.metrics["selected_val_f1"] == 0.9
    assert {"selection/candidates.csv", "selection/reason.txt"} <= artifacts


def test_the_test_evaluation_needs_an_open_run(
    trained_pipeline: Pipeline, sample_frame: pd.DataFrame
) -> None:
    with pytest.raises(RuntimeError, match="start_run"):
        evaluate_on_test(trained_pipeline, sample_frame[NAMES], sample_frame[TARGET], 0.5)


def test_the_test_evaluation_logs_scores_fairness_and_any_reuse(
    connected: None, trained_pipeline: Pipeline, sample_frame: pd.DataFrame
) -> None:
    X, y = sample_frame[NAMES], sample_frame[TARGET]
    baseline = majority_baseline().fit(X, y)

    with tracking.start_run("select", "logistic", "final", owner="Rei") as first:
        result = evaluate_on_test(trained_pipeline, X, y, 0.5, {"baseline": (baseline, 0.5)})
    with tracking.start_run("select", "logistic", "again", owner="Rei") as second:
        again = evaluate_on_test(trained_pipeline, X, y, 0.5)

    logged = mlflow.get_run(first.info.run_id).data
    assert logged.tags["test_reuse"] == "false"
    assert mlflow.get_run(second.info.run_id).data.tags["test_reuse"] == "true"
    assert (result.reused, again.reused) == (False, True)
    assert logged.metrics["test_f1"] == pytest.approx(result.selected.metrics["f1"])
    assert logged.metrics["test_baseline_f1"] == 0
    assert "test_fairness_gender_recall_gap" in logged.metrics
    assert result.table().index.tolist() == ["selected", "baseline"]


def test_the_checks_compare_with_the_targets_and_the_baselines(
    connected: None, trained_pipeline: Pipeline, sample_frame: pd.DataFrame
) -> None:
    X, y = sample_frame[NAMES], sample_frame[TARGET]
    runs = pd.DataFrame(
        [
            run("tune-forest-default", "forest", 0.9, **FOREST),
            run("tune-logistic-default", "logistic", 0.8),
        ]
    )
    candidate = select_best(runs)
    with tracking.start_run("select", "forest", "final", owner="Rei"):
        result = evaluate_on_test(
            trained_pipeline, X, y, 0.5, {"baseline": (majority_baseline().fit(X, y), 0.5)}
        )

    checks = evaluation_checks(result, candidate, runs)

    assert checks["check"].tolist() == ["1", "1", "1", "2", "3"]
    assert checks.loc[2, "met"]
    assert checks.loc[3, "met"]
    assert checks.loc[4, "met"] == result.fairness.within_target
