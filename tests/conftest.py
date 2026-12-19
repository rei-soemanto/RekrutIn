from collections.abc import Iterator
from pathlib import Path
from shutil import copyfile

import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from rekrutin import tracking
from rekrutin.config import load_config, load_features
from rekrutin.features import build_pipeline

SAMPLE_ROWS = 200
SAMPLE_SEED = 7


@pytest.fixture(scope="session")
def generated_sample() -> pd.DataFrame:
    rng = np.random.default_rng(SAMPLE_SEED)
    sample = pd.DataFrame(
        {
            "Age": rng.integers(20, 51, SAMPLE_ROWS),
            "Gender": rng.integers(0, 2, SAMPLE_ROWS),
            "EducationLevel": rng.integers(1, 5, SAMPLE_ROWS),
            "ExperienceYears": rng.integers(0, 16, SAMPLE_ROWS),
            "PreviousCompanies": rng.integers(1, 6, SAMPLE_ROWS),
            "DistanceFromCompany": rng.uniform(1, 50, SAMPLE_ROWS),
            "InterviewScore": rng.integers(0, 101, SAMPLE_ROWS),
            "SkillScore": rng.integers(0, 101, SAMPLE_ROWS),
            "PersonalityScore": rng.integers(0, 101, SAMPLE_ROWS),
            "RecruitmentStrategy": rng.integers(1, 4, SAMPLE_ROWS),
        }
    )
    score = (
        sample["InterviewScore"]
        + sample["SkillScore"]
        + sample["PersonalityScore"]
        + 60 * (sample["RecruitmentStrategy"] == 1)
        + rng.normal(0, 20, SAMPLE_ROWS)
    )
    sample["HiringDecision"] = (score > score.quantile(0.7)).astype(int)
    return sample


@pytest.fixture(scope="session")
def trained_pipeline(generated_sample: pd.DataFrame) -> Pipeline:
    definitions = load_features()
    pipeline = build_pipeline(LogisticRegression(max_iter=2000))
    return pipeline.fit(
        generated_sample[definitions.names], generated_sample[definitions.target.name]
    )


@pytest.fixture
def sample_frame(generated_sample: pd.DataFrame) -> pd.DataFrame:
    return generated_sample.copy()


@pytest.fixture(scope="session")
def empty_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("store") / "mlflow.db"
    mlflow.MlflowClient(f"sqlite:///{path.as_posix()}").search_experiments()
    return path


@pytest.fixture
def tracking_uri(empty_store: Path, tmp_path: Path) -> Iterator[str]:
    previous = mlflow.get_tracking_uri()
    uri = f"sqlite:///{copyfile(empty_store, tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    yield uri
    mlflow.set_tracking_uri(previous)


@pytest.fixture
def connected(tracking_uri: str, tmp_path: Path) -> None:
    mlflow.create_experiment(
        load_config().mlflow.experiment, artifact_location=(tmp_path / "artifacts").as_uri()
    )
    tracking.connect(tracking_uri)
