from pathlib import Path

import mlflow
import pandas as pd
import pytest
from matplotlib.figure import Figure
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rekrutin import tracking
from rekrutin.config import load_config, load_features
from rekrutin.data import file_hash
from rekrutin.metrics import Evaluation


@pytest.fixture
def pipeline(sample_frame: pd.DataFrame) -> Pipeline:
    steps = [("scale", StandardScaler()), ("classify", LogisticRegression())]
    return Pipeline(steps).fit(
        sample_frame[load_features().names], sample_frame[load_features().target.name]
    )


def artifact_paths(run_id: str, folder: str) -> list[str]:
    return [item.path for item in mlflow.MlflowClient().list_artifacts(run_id, folder)]


def test_connect_selects_the_configured_experiment(connected: None, tracking_uri: str) -> None:
    with tracking.start_run("tune", "xgboost", "balanced", owner="Rei") as run:
        experiment = mlflow.get_experiment(run.info.experiment_id)

    assert mlflow.get_tracking_uri() == tracking_uri
    assert experiment.name == "rekrutin-hiring"


def test_connect_says_how_to_start_a_missing_server() -> None:
    with pytest.raises(ConnectionError, match="uv run mlflow ui"):
        tracking.connect("http://127.0.0.1:9")


def test_start_command_uses_the_configured_port_and_one_worker() -> None:
    port = load_config().mlflow.tracking_uri.rsplit(":", 1)[1]

    assert f"--port {port} " in tracking.START_COMMAND
    assert tracking.START_COMMAND.endswith("--workers 1")


def test_a_run_has_the_standard_name_and_tags(connected: None) -> None:
    with tracking.start_run("tune", "xgboost", "balanced", owner="Rei") as run:
        pass

    tags = mlflow.get_run(run.info.run_id).data.tags
    assert run.info.run_name == "tune-xgboost-balanced"
    assert {name: value for name, value in tags.items() if not name.startswith("mlflow.")} == {
        "stage": "tune",
        "model": "xgboost",
        "variant": "balanced",
        "owner": "Rei",
        "data_version": file_hash()[:12],
        "split_seed": "42",
    }


@pytest.mark.parametrize("part", ["", "Tune", "two words", "-tune"])
def test_a_badly_named_run_is_not_started(part: str) -> None:
    with pytest.raises(ValueError, match="lowercase letters"):
        tracking.start_run(part, "xgboost", "default", owner="Rei")

    assert mlflow.active_run() is None


def test_params_metrics_charts_and_files_are_logged(connected: None, tmp_path: Path) -> None:
    note = tmp_path / "note.md"
    note.write_text("A note", encoding="utf-8")

    with tracking.start_run("baseline", "logistic", "default", owner="Rei") as run:
        tracking.log_params({"C": 1.0, "max_depth": None})
        tracking.log_metrics({"f1": 0.5, "recall": 1}, prefix="val")
        tracking.log_figures({"roc-curve": Figure()})
        tracking.log_files([note], "notes")

    data = mlflow.get_run(run.info.run_id).data
    assert data.params == {"C": "1.0", "max_depth": "None"}
    assert data.metrics == {"val_f1": 0.5, "val_recall": 1.0}
    assert artifact_paths(run.info.run_id, "charts") == ["charts/roc-curve.png"]
    assert artifact_paths(run.info.run_id, "notes") == ["notes/note.md"]


def test_an_evaluation_is_logged_with_its_prefix(connected: None) -> None:
    evaluation = Evaluation(
        metrics={"f1": 0.7}, report="report text", figures={"roc-curve": Figure()}
    )

    with tracking.start_run("tune", "logistic", "default", owner="Rei") as run:
        tracking.log_evaluation(evaluation, "val")

    assert mlflow.get_run(run.info.run_id).data.metrics == {"val_f1": 0.7}
    assert artifact_paths(run.info.run_id, "charts") == ["charts/val-roc-curve.png"]
    assert artifact_paths(run.info.run_id, "reports") == ["reports/val-classification-report.txt"]


def test_a_registered_model_predicts_like_the_logged_one(
    connected: None, pipeline: Pipeline, sample_frame: pd.DataFrame
) -> None:
    X = sample_frame[load_features().names]
    with tracking.start_run("tune", "logistic", "default", owner="Rei") as run:
        tracking.log_model(pipeline, X)

    version = tracking.register(run.info.run_id)
    loaded = mlflow.sklearn.load_model(f"models:/RekrutIn/{version}")

    assert version == "1"
    assert (loaded.predict_proba(X) == pipeline.predict_proba(X)).all()
    assert tracking.register(run.info.run_id) == "2"


def test_the_summary_lists_every_run_in_stage_order(connected: None) -> None:
    for stage, model, f1 in [
        ("tune", "tree", 0.7),
        ("baseline", "majority", 0.0),
        ("tune", "forest", 0.8),
    ]:
        with tracking.start_run(stage, model, "default", owner="Rei"):
            tracking.log_params({"threshold": 0.5})
            tracking.log_metrics({"f1": f1}, prefix="val")
    with tracking.start_run("data-report", "eda", "v1", owner="Rei"):
        tracking.log_metrics({"issues": 0}, prefix="data")

    summary = tracking.run_summary()

    assert summary.index.tolist() == [
        "data-report-eda-v1",
        "baseline-majority-default",
        "tune-forest-default",
        "tune-tree-default",
    ]
    assert summary.loc["tune-forest-default", "val_f1"] == 0.8
    assert summary.loc["tune-tree-default", "threshold"] == 0.5
    assert {"stage", "owner", "test_f1", "test_reuse"} <= set(summary.columns)


def test_the_summary_needs_runs(connected: None) -> None:
    with pytest.raises(ValueError, match="no runs"):
        tracking.run_summary()
