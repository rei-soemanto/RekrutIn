from dataclasses import dataclass

import mlflow
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from rekrutin import tracking
from rekrutin.config import GridValue, load_config
from rekrutin.fairness import FairnessReport, fairness_report, log_fairness
from rekrutin.features import CLASSIFY, build_pipeline
from rekrutin.metrics import Evaluation, classification_metrics, evaluate
from rekrutin.tuning import BALANCED, make_estimator

CANDIDATE_STAGES = ("tune", "threshold")
SIMPLICITY = ("logistic", "tree", "svm", "forest", "xgboost")
LOGISTIC_RUN = "tune-logistic-default"
TABLE_METRICS = ("f1", "recall", "precision", "roc_auc", "accuracy")
TIE = 1e-12


@dataclass(frozen=True)
class Candidate:
    run_id: str
    run_name: str
    model: str
    variant: str
    params: dict[str, GridValue]
    threshold: float
    val_f1: float
    val_roc_auc: float
    reason: str


@dataclass(frozen=True)
class FinalEvaluation:
    selected: Evaluation
    fairness: FairnessReport
    references: dict[str, dict[str, float]]
    reused: bool

    def table(self) -> pd.DataFrame:
        rows = {"selected": self.selected.metrics} | self.references
        return pd.DataFrame(
            {name: [metrics[metric] for metric in TABLE_METRICS] for name, metrics in rows.items()},
            index=list(TABLE_METRICS),
        ).T


def candidate_runs(run_ids: list[str] | None = None) -> pd.DataFrame:
    found = [
        mlflow.search_runs(
            experiment_names=[load_config().mlflow.experiment],
            filter_string=f"tags.stage = '{stage}'",
            output_format="pandas",
        )
        for stage in CANDIDATE_STAGES
    ]
    runs = pd.concat([part for part in found if not part.empty] or [pd.DataFrame()])
    if run_ids is not None and not runs.empty:
        runs = runs[runs["run_id"].isin(run_ids)]
    if runs.empty:
        raise ValueError("no tuning or threshold runs to choose from")
    table = pd.DataFrame(
        {
            "run": runs["tags.mlflow.runName"],
            "run_id": runs["run_id"],
            "stage": runs["tags.stage"],
            "model": runs["tags.model"],
            "variant": runs["params.variant"],
            "threshold": runs["params.threshold"].astype(float),
            "cv_f1": runs["metrics.cv_f1"],
            "val_f1": runs["metrics.val_f1"],
            "val_roc_auc": runs["metrics.val_roc_auc"],
            "val_recall": runs["metrics.val_recall"],
            "val_precision": runs["metrics.val_precision"],
        }
    )
    params = runs[[column for column in runs if column.startswith("params.")]]
    table = pd.concat([table, params], axis=1)
    return table.sort_values(["val_f1", "val_roc_auc"], ascending=False).reset_index(drop=True)


def select_best(runs: pd.DataFrame) -> Candidate:
    margin = load_config().simpler_model_margin
    best = runs.sort_values(["val_f1", "val_roc_auc"], ascending=False).iloc[0]
    close = runs[runs["val_f1"] >= best["val_f1"] - margin - TIE]
    close = close.assign(simplicity=close["model"].map(SIMPLICITY.index)).sort_values(
        ["simplicity", "val_f1", "val_roc_auc"], ascending=[True, False, False]
    )
    chosen = close.iloc[0]
    return Candidate(
        run_id=chosen["run_id"],
        run_name=chosen["run"],
        model=chosen["model"],
        variant=chosen["variant"],
        params=_grid_params(chosen),
        threshold=float(chosen["threshold"]),
        val_f1=float(chosen["val_f1"]),
        val_roc_auc=float(chosen["val_roc_auc"]),
        reason=_reason(chosen, best, runs, margin),
    )


def retrain(
    candidate: Candidate, X: pd.DataFrame, y: pd.Series, drop: tuple[str, ...] = ()
) -> Pipeline:
    class_weight = BALANCED if candidate.variant == BALANCED else None
    pipeline = build_pipeline(make_estimator(candidate.model, class_weight, y), drop=drop)
    pipeline.set_params(**{f"{CLASSIFY}__{key}": value for key, value in candidate.params.items()})
    return pipeline.fit(X, y)


def log_selection(candidate: Candidate, runs: pd.DataFrame) -> None:
    tracking.log_params(
        {
            "model": candidate.model,
            "variant": candidate.variant,
            "selected_run": candidate.run_name,
            "selected_run_id": candidate.run_id,
            "threshold": candidate.threshold,
            "trained_on": "train+validation",
            "reason": candidate.reason[:500],
        }
        | candidate.params
    )
    tracking.log_metrics(
        {"f1": candidate.val_f1, "roc_auc": candidate.val_roc_auc}, prefix="selected_val"
    )
    tracking.log_table(runs, "selection/candidates.csv")
    mlflow.log_text(candidate.reason, "selection/reason.txt")


def evaluate_on_test(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
    references: dict[str, tuple[Pipeline, float]] | None = None,
) -> FinalEvaluation:
    run = mlflow.active_run()
    if run is None:
        raise RuntimeError("open a run with tracking.start_run(...) before the test evaluation")
    reused = _test_rows_used_before(run.info.run_id)
    mlflow.set_tag("test_reuse", str(reused).lower())
    selected = evaluate(pipeline, X_test, y_test, threshold)
    tracking.log_evaluation(selected, prefix="test")
    fairness = fairness_report(pipeline, X_test, y_test, threshold)
    log_fairness(fairness, prefix="test")
    scores = {}
    for name, (reference, reference_threshold) in (references or {}).items():
        y_prob = reference.predict_proba(X_test)[:, 1]
        scores[name] = classification_metrics(y_test, y_prob, reference_threshold)
        tracking.log_metrics(scores[name], prefix=f"test_{name}")
    return FinalEvaluation(selected, fairness, scores, reused)


def evaluation_checks(
    result: FinalEvaluation, candidate: Candidate, runs: pd.DataFrame, baseline: str = "baseline"
) -> pd.DataFrame:
    config = load_config()
    test = result.selected.metrics
    logistic = runs.loc[runs["run"] == LOGISTIC_RUN, "val_f1"]
    logistic_f1 = float(logistic.max()) if len(logistic) else np.nan
    rows = [
        ("1", "test F1", test["f1"], f">= {config.targets.f1:g}", test["f1"] >= config.targets.f1),
        (
            "1",
            "test ROC-AUC",
            test["roc_auc"],
            f">= {config.targets.roc_auc:g}",
            test["roc_auc"] >= config.targets.roc_auc,
        ),
        (
            "1",
            "test F1 above the majority baseline",
            test["f1"],
            f"> {result.references[baseline]['f1']:.3f}",
            test["f1"] > result.references[baseline]["f1"],
        ),
        (
            "2",
            f"validation F1 at least that of {LOGISTIC_RUN}",
            candidate.val_f1,
            f">= {logistic_f1:.3f}",
            candidate.val_f1 >= logistic_f1,
        ),
        (
            "3",
            "largest recall gap on the test rows",
            result.fairness.recall_gap,
            f"<= {config.fairness_gap:g}",
            result.fairness.within_target,
        ),
    ]
    table = pd.DataFrame(rows, columns=["check", "measure", "value", "target", "met"])
    return table.astype({"met": bool})


def log_checks(checks: pd.DataFrame) -> None:
    tracking.log_table(checks, "selection/checks.csv")
    mlflow.log_metric("checks_met", int(checks["met"].sum()))
    mlflow.log_metric("checks_total", len(checks))


def _grid_params(row: pd.Series) -> dict[str, GridValue]:
    grid = dict(load_config().grids[row["model"]])
    if row["variant"] == BALANCED:
        grid.pop("class_weight", None)
    params = {}
    for key, values in grid.items():
        logged = row[f"params.{key}"]
        matches = [value for value in values if str(value) == logged]
        if not matches:
            raise ValueError(f"{row['run']} logged {key}={logged!r}, which is not in its grid")
        params[key] = matches[0]
    return params


def _reason(chosen: pd.Series, best: pd.Series, runs: pd.DataFrame, margin: float) -> str:
    if chosen["run"] == best["run"]:
        tied = runs[(runs["val_f1"] - best["val_f1"]).abs() <= TIE]
        text = f"{chosen['run']} has the highest validation F1 ({chosen['val_f1']:.3f})"
        if len(tied) > 1:
            text += f"; its ROC-AUC ({chosen['val_roc_auc']:.3f}) broke the tie"
        return text + f", with threshold {float(chosen['threshold']):g}."
    return (
        f"{chosen['run']} (validation F1 {chosen['val_f1']:.3f}) is within {margin:g} of the best,"
        f" {best['run']} ({best['val_f1']:.3f}), and {chosen['model']} is a simpler model than"
        f" {best['model']}, so it is preferred. Threshold {float(chosen['threshold']):g}."
    )


def _test_rows_used_before(current_run_id: str) -> bool:
    earlier = mlflow.search_runs(
        experiment_names=[load_config().mlflow.experiment],
        filter_string="metrics.test_f1 >= 0",
        output_format="pandas",
    )
    return bool((earlier["run_id"] != current_run_id).any()) if len(earlier) else False
