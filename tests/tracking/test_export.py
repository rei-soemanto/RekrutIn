import json
import pickle
from pathlib import Path

import mlflow
import pandas as pd
import pytest
import sklearn
from sklearn.pipeline import Pipeline

from rekrutin import tracking
from rekrutin.config import load_features
from rekrutin.explain import reference_values
from rekrutin.export import export, read_info

NAMES = load_features().names


def logged_run(pipeline: Pipeline, X: pd.DataFrame) -> str:
    with tracking.start_run("select", "logistic", "final", owner="Rei") as run:
        tracking.log_params({"model": "logistic", "threshold": 0.42})
        tracking.log_model(pipeline, X)
    return run.info.run_id


def test_the_export_writes_the_registered_model_and_its_metadata(
    connected: None, trained_pipeline: Pipeline, sample_frame: pd.DataFrame, tmp_path: Path
) -> None:
    X = sample_frame[NAMES]
    run_id = logged_run(trained_pipeline, X)

    model_path, info_path = export(run_id, reference_values(X), X, tmp_path)

    info = json.loads(info_path.read_text(encoding="utf-8"))
    assert model_path == tmp_path / "model.pkl"
    assert set(info) == {
        "version",
        "runId",
        "modelName",
        "algorithm",
        "threshold",
        "features",
        "reference",
        "sklearnVersion",
        "xgboostVersion",
        "exportedAt",
    }
    assert info["version"] == "1"
    assert info["runId"] == run_id
    assert info["modelName"] == "RekrutIn"
    assert info["algorithm"] == "Logistic Regression"
    assert info["threshold"] == 0.42
    assert info["features"] == NAMES
    assert info["sklearnVersion"] == sklearn.__version__
    assert read_info(tmp_path).run_id == run_id
    with model_path.open("rb") as file:
        exported = pickle.load(file)
    assert exported.predict_proba(X).tolist() == trained_pipeline.predict_proba(X).tolist()


def test_each_export_registers_a_new_version(
    connected: None, trained_pipeline: Pipeline, sample_frame: pd.DataFrame, tmp_path: Path
) -> None:
    X = sample_frame[NAMES]
    reference = reference_values(X)

    export(logged_run(trained_pipeline, X), reference, X, tmp_path)
    export(logged_run(trained_pipeline, X), reference, X, tmp_path)

    assert read_info(tmp_path).version == "2"
    versions = mlflow.MlflowClient().search_model_versions("name='RekrutIn'")
    assert len(versions) == 2


def test_the_committed_model_matches_its_metadata() -> None:
    folder = Path(__file__).resolve().parents[2] / "models"
    if not (folder / "model.pkl").exists():
        pytest.skip("no exported model yet")

    info = read_info(folder)

    assert info.features == NAMES
    assert info.sklearn_version == sklearn.__version__
    assert set(info.reference) == set(NAMES)
