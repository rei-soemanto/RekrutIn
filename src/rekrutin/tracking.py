import logging
import re
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import mlflow
import pandas as pd
import sklearn
import xgboost
from matplotlib.figure import Figure
from mlflow.models import infer_signature
from sklearn.pipeline import Pipeline

from rekrutin.config import load_config
from rekrutin.data import file_hash
from rekrutin.metrics import Evaluation

MODEL_NAME = "model"
NAME_PART = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
START_COMMAND = "uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5050 --workers 1"
QUIET_LOGGERS = ("mlflow.sklearn", "mlflow.utils.environment", "mlflow.models.model")
STAGE_ORDER = ("data-report", "baseline", "tune", "threshold", "select", "fairness")
SUMMARY_METRICS = (
    "cv_f1",
    "val_f1",
    "val_recall",
    "val_precision",
    "val_roc_auc",
    "test_f1",
    "test_roc_auc",
)


def connect(tracking_uri: str | None = None) -> None:
    settings = load_config().mlflow
    uri = tracking_uri or settings.tracking_uri
    if uri.startswith("http"):
        _check_server(uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(settings.experiment)


def start_run(stage: str, model: str, variant: str, owner: str) -> mlflow.ActiveRun:
    for part in (stage, model, variant):
        if not NAME_PART.fullmatch(part):
            raise ValueError(f"{part!r} must use lowercase letters, numbers and hyphens")
    return mlflow.start_run(
        run_name=f"{stage}-{model}-{variant}",
        tags={
            "stage": stage,
            "model": model,
            "variant": variant,
            "owner": owner,
            "data_version": file_hash()[:12],
            "split_seed": str(load_config().seed),
        },
    )


def log_params(params: dict[str, object]) -> None:
    mlflow.log_params(params)


def log_metrics(metrics: dict[str, float], prefix: str) -> None:
    mlflow.log_metrics({f"{prefix}_{name}": float(value) for name, value in metrics.items()})


def log_figures(figures: dict[str, Figure]) -> None:
    for name, figure in figures.items():
        mlflow.log_figure(figure, f"charts/{name}.png")


def log_files(paths: list[Path], folder: str) -> None:
    for path in paths:
        mlflow.log_artifact(str(path), folder)


def log_table(table: pd.DataFrame, path: str) -> None:
    mlflow.log_text(table.to_csv(index=False), path)


def log_evaluation(evaluation: Evaluation, prefix: str) -> None:
    log_metrics(evaluation.metrics, prefix)
    log_figures({f"{prefix}-{name}": figure for name, figure in evaluation.figures.items()})
    mlflow.log_text(evaluation.report, f"reports/{prefix}-classification-report.txt")


@contextmanager
def _quiet_model_logging() -> Iterator[None]:
    loggers = [logging.getLogger(name) for name in QUIET_LOGGERS]
    levels = [logger.level for logger in loggers]
    for logger in loggers:
        logger.setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*Inferred schema contains integer.*")
            yield
    finally:
        for logger, level in zip(loggers, levels, strict=True):
            logger.setLevel(level)


def log_model(pipeline: Pipeline, X_example: pd.DataFrame) -> None:
    with _quiet_model_logging():
        _log_sklearn_model(pipeline, X_example)


def _log_sklearn_model(pipeline: Pipeline, X_example: pd.DataFrame) -> None:
    mlflow.sklearn.log_model(
        pipeline,
        name=MODEL_NAME,
        serialization_format="pickle",
        signature=infer_signature(X_example, pipeline.predict(X_example)),
        input_example=X_example.head(3),
        pip_requirements=[
            f"scikit-learn=={sklearn.__version__}",
            f"xgboost=={xgboost.__version__}",
            f"pandas=={pd.__version__}",
        ],
    )


def register(run_id: str) -> str:
    registered_name = load_config().mlflow.registered_model
    return str(mlflow.register_model(f"runs:/{run_id}/{MODEL_NAME}", registered_name).version)


def run_summary() -> pd.DataFrame:
    runs = mlflow.search_runs(
        experiment_names=[load_config().mlflow.experiment], output_format="pandas"
    )
    if runs.empty:
        raise ValueError("no runs in the experiment yet")
    table = pd.DataFrame(
        {
            "run": runs["tags.mlflow.runName"],
            "stage": runs["tags.stage"],
            "owner": runs["tags.owner"],
            "threshold": pd.to_numeric(runs.get("params.threshold"), errors="coerce"),
        }
    )
    for metric in SUMMARY_METRICS:
        table[metric] = runs.get(f"metrics.{metric}")
    table["test_reuse"] = runs.get("tags.test_reuse")
    table["stage_order"] = table["stage"].map({stage: n for n, stage in enumerate(STAGE_ORDER)})
    table = table.sort_values(
        ["stage_order", "val_f1"], ascending=[True, False], na_position="last"
    )
    return table.drop(columns="stage_order").set_index("run")


def _check_server(uri: str) -> None:
    try:
        with urlopen(f"{uri}/health", timeout=5) as response:
            healthy = response.status == 200
    except (URLError, OSError):
        healthy = False
    if not healthy:
        raise ConnectionError(f"No MLflow server at {uri}. Start it first: {START_COMMAND}")
