from dataclasses import dataclass

import mlflow
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from rekrutin import tracking
from rekrutin.config import GridValue, load_config
from rekrutin.features import CLASSIFY, PREPROCESS, build_pipeline
from rekrutin.metrics import (
    SCORERS,
    Evaluation,
    classification_metrics,
    evaluate,
    predict_labels,
)

MODEL_NAMES = ("logistic", "tree", "forest", "xgboost", "svm")
BALANCED = "balanced"
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


@dataclass(frozen=True)
class TrainedModel:
    name: str
    variant: str
    pipeline: Pipeline
    params: dict[str, object]
    cv_metrics: dict[str, float]
    candidates: int


@dataclass(frozen=True)
class RunResult:
    run_name: str
    run_id: str
    model: TrainedModel
    threshold: float
    validation: Evaluation


def make_estimator(
    name: str, class_weight: str | None = None, y: pd.Series | None = None
) -> BaseEstimator:
    seed = load_config().seed
    if name == "logistic":
        return LogisticRegression(max_iter=5000, class_weight=class_weight, random_state=seed)
    if name == "tree":
        return DecisionTreeClassifier(class_weight=class_weight, random_state=seed)
    if name == "forest":
        return RandomForestClassifier(class_weight=class_weight, random_state=seed)
    if name == "svm":
        return SVC(probability=True, class_weight=class_weight, random_state=seed)
    if name == "xgboost":
        weight = 1.0
        if class_weight == BALANCED:
            if y is None:
                raise ValueError("balanced XGBoost needs the training labels for its weight")
            weight = float((y == 0).sum() / (y == 1).sum())
        return XGBClassifier(
            scale_pos_weight=weight, eval_metric="logloss", n_jobs=1, random_state=seed
        )
    raise ValueError(f"unknown model {name!r}: choose one of {', '.join(MODEL_NAMES)}")


def param_grid(name: str, class_weight: str | None = None) -> dict[str, list[GridValue]]:
    grids = load_config().grids
    if name not in grids:
        raise ValueError(f"no grid for {name!r} in shared/config.json")
    grid = {key: values for key, values in grids[name].items()}
    if class_weight is not None:
        grid.pop("class_weight", None)
    return {f"{CLASSIFY}__{key}": values for key, values in grid.items()}


def cross_validation() -> StratifiedKFold:
    config = load_config()
    return StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.seed)


def tune(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    class_weight: str | None = None,
    grid: dict[str, list[GridValue]] | None = None,
    n_jobs: int = -1,
) -> TrainedModel:
    search = GridSearchCV(
        build_pipeline(make_estimator(name, class_weight, y)),
        param_grid(name, class_weight) if grid is None else _prefixed(grid),
        scoring=SCORERS,
        refit=load_config().scoring,
        cv=cross_validation(),
        n_jobs=n_jobs,
        error_score="raise",
    ).fit(X, y)
    best = search.best_index_
    results = search.cv_results_
    cv_metrics = {}
    for metric in SCORERS:
        cv_metrics[metric] = float(results[f"mean_test_{metric}"][best])
        cv_metrics[f"{metric}_std"] = float(results[f"std_test_{metric}"][best])
    return TrainedModel(
        name=name,
        variant=class_weight or "default",
        pipeline=search.best_estimator_,
        params={
            key.removeprefix(f"{CLASSIFY}__"): value for key, value in search.best_params_.items()
        },
        cv_metrics=cv_metrics,
        candidates=len(results["params"]),
    )


def cross_validated(
    name: str, variant: str, pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, n_jobs: int = -1
) -> TrainedModel:
    scores = cross_validate(pipeline, X, y, scoring=SCORERS, cv=cross_validation(), n_jobs=n_jobs)
    cv_metrics = {}
    for metric in SCORERS:
        cv_metrics[metric] = float(np.mean(scores[f"test_{metric}"]))
        cv_metrics[f"{metric}_std"] = float(np.std(scores[f"test_{metric}"]))
    return TrainedModel(
        name=name,
        variant=variant,
        pipeline=pipeline.fit(X, y),
        params={},
        cv_metrics=cv_metrics,
        candidates=1,
    )


def threshold_for(y_true: pd.Series | np.ndarray, y_prob: np.ndarray) -> float:
    default = load_config().threshold
    scores = [
        f1_score(y_true, predict_labels(y_prob, value), zero_division=0) for value in THRESHOLDS
    ]
    best = max(scores)
    tied = [value for value, score in zip(THRESHOLDS, scores, strict=True) if score == best]
    return float(min(tied, key=lambda value: (abs(value - default), value)))


def best_threshold(pipeline: Pipeline, X_val: pd.DataFrame, y_val: pd.Series) -> float:
    return threshold_for(y_val, pipeline.predict_proba(X_val)[:, 1])


def log_run(
    model: TrainedModel,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    threshold: float | None = None,
) -> RunResult:
    run = _active_run()
    chosen = load_config().threshold if threshold is None else threshold
    validation = evaluate(model.pipeline, X_val, y_val, chosen)
    tracking.log_params(_run_params(model, chosen))
    tracking.log_metrics(model.cv_metrics, prefix="cv")
    tracking.log_evaluation(validation, prefix="val")
    tracking.log_model(model.pipeline, X_train)
    return RunResult(run.info.run_name, run.info.run_id, model, chosen, validation)


def log_threshold_run(
    result: RunResult, X_train: pd.DataFrame, X_val: pd.DataFrame, y_val: pd.Series
) -> RunResult:
    y_prob = result.model.pipeline.predict_proba(X_val)[:, 1]
    at_default = classification_metrics(y_val, y_prob, load_config().threshold)
    tracking.log_params({"base_run": result.run_name})
    tracking.log_metrics(
        {name: at_default[name] for name in ("f1", "recall", "precision")}, prefix="val_default"
    )
    return log_run(result.model, X_train, X_val, y_val, threshold_for(y_val, y_prob))


def top_models(results: list[RunResult], count: int = 2) -> list[RunResult]:
    ranked = sorted(
        results,
        key=lambda result: (result.validation.metrics["f1"], result.validation.metrics["roc_auc"]),
        reverse=True,
    )
    chosen: list[RunResult] = []
    for result in ranked:
        if result.model.name not in {picked.model.name for picked in chosen}:
            chosen.append(result)
    return chosen[:count]


def comparison(results: list[RunResult]) -> pd.DataFrame:
    rows = [
        {
            "run": result.run_name,
            "threshold": result.threshold,
            "cv_f1": result.model.cv_metrics["f1"],
            "cv_f1_std": result.model.cv_metrics["f1_std"],
            "val_f1": result.validation.metrics["f1"],
            "val_recall": result.validation.metrics["recall"],
            "val_precision": result.validation.metrics["precision"],
            "val_roc_auc": result.validation.metrics["roc_auc"],
            "val_accuracy": result.validation.metrics["accuracy"],
        }
        for result in results
    ]
    table = pd.DataFrame(rows).sort_values(["val_f1", "val_roc_auc"], ascending=False)
    return table.set_index("run")


def _prefixed(grid: dict[str, list[GridValue]]) -> dict[str, list[GridValue]]:
    return {f"{CLASSIFY}__{key}": values for key, values in grid.items()}


def _run_params(model: TrainedModel, threshold: float) -> dict[str, object]:
    config = load_config()
    classifier = model.pipeline.named_steps[CLASSIFY]
    features = [
        name
        for part, _, columns in model.pipeline.named_steps[PREPROCESS].transformers_
        if part != "remainder"
        for name in columns
    ]
    params: dict[str, object] = {
        "model": model.name,
        "variant": model.variant,
        "estimator": type(classifier).__name__,
        "seed": config.seed,
        "cv_folds": config.cv_folds,
        "scoring": config.scoring,
        "candidates": model.candidates,
        "threshold": threshold,
        "features": ",".join(features),
        "class_weight": getattr(classifier, "class_weight", None),
    }
    if isinstance(classifier, XGBClassifier):
        params["scale_pos_weight"] = round(classifier.scale_pos_weight, 4)
    return params | model.params


def _active_run() -> mlflow.ActiveRun:
    run = mlflow.active_run()
    if run is None:
        raise RuntimeError("open a run with tracking.start_run(...) before logging it")
    return run
