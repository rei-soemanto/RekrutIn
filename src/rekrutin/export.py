import pickle
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.pipeline import Pipeline

from rekrutin import tracking
from rekrutin.config import MODELS_DIR, ModelInfo, load_config, load_features

MODEL_FILE = "model.pkl"
INFO_FILE = "model.json"
ALGORITHMS = {
    "logistic": "Logistic Regression",
    "tree": "Decision Tree",
    "forest": "Random Forest",
    "xgboost": "XGBoost",
    "svm": "Support Vector Machine",
    "majority": "Majority class",
}


def export(
    run_id: str, reference: dict[str, float], X_check: pd.DataFrame, folder: Path = MODELS_DIR
) -> tuple[Path, Path]:
    version = tracking.register(run_id)
    name = load_config().mlflow.registered_model
    registered = mlflow.sklearn.load_model(f"models:/{name}/{version}")
    params = mlflow.get_run(run_id).data.params
    folder.mkdir(parents=True, exist_ok=True)
    model_path = folder / MODEL_FILE
    with model_path.open("wb") as file:
        pickle.dump(registered, file, protocol=pickle.HIGHEST_PROTOCOL)
    info = ModelInfo(
        version=version,
        run_id=run_id,
        model_name=name,
        algorithm=ALGORITHMS[params["model"]],
        threshold=float(params["threshold"]),
        features=load_features().names,
        reference=reference,
        sklearn_version=sklearn.__version__,
        xgboost_version=xgboost.__version__,
        exported_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    info_path = folder / INFO_FILE
    info_path.write_text(info.model_dump_json(by_alias=True, indent=2) + "\n", encoding="utf-8")
    _check_same_probabilities(registered, model_path, X_check)
    return model_path, info_path


def read_info(folder: Path = MODELS_DIR) -> ModelInfo:
    return ModelInfo.model_validate_json((folder / INFO_FILE).read_text(encoding="utf-8"))


def _check_same_probabilities(registered: Pipeline, model_path: Path, X: pd.DataFrame) -> None:
    with model_path.open("rb") as file:
        exported = pickle.load(file)
    if not np.array_equal(exported.predict_proba(X), registered.predict_proba(X)):
        raise ValueError(f"{model_path.name} does not give the registered model's probabilities")
