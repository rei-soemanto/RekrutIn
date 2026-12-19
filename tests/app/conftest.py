import pickle
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
import sklearn
import xgboost
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

from app.main import create_app
from rekrutin.config import ModelInfo, load_features
from rekrutin.explain import reference_values

VALID = {
    "age": 30,
    "gender": 1,
    "educationLevel": 3,
    "experienceYears": 6,
    "previousCompanies": 2,
    "distanceFromCompany": 12.5,
    "interviewScore": 80,
    "skillScore": 75,
    "personalityScore": 60,
    "recruitmentStrategy": 1,
}


def model_info(reference: dict[str, float], **changes: str) -> ModelInfo:
    values = {
        "version": "3",
        "runId": "0123456789abcdef",
        "modelName": "RekrutIn",
        "algorithm": "Logistic Regression",
        "threshold": 0.4,
        "features": load_features().names,
        "reference": reference,
        "sklearnVersion": sklearn.__version__,
        "xgboostVersion": xgboost.__version__,
        "exportedAt": "2026-12-19T00:00:00+00:00",
    }
    return ModelInfo.model_validate(values | changes)


def write_model(folder: Path, pipeline: Pipeline, info: ModelInfo) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "model.pkl").open("wb") as file:
        pickle.dump(pipeline, file)
    (folder / "model.json").write_text(info.model_dump_json(by_alias=True), encoding="utf-8")
    return folder


@pytest.fixture(scope="session")
def reference(generated_sample: pd.DataFrame) -> dict[str, float]:
    return reference_values(generated_sample[load_features().names])


@pytest.fixture(scope="session")
def model_dir(
    trained_pipeline: Pipeline,
    reference: dict[str, float],
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    return write_model(tmp_path_factory.mktemp("models"), trained_pipeline, model_info(reference))


@pytest.fixture(scope="session")
def client(model_dir: Path) -> Iterator[TestClient]:
    with TestClient(create_app(model_dir)) as test_client:
        yield test_client
