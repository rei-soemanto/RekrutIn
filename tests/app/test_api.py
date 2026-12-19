import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

from app.main import create_app
from app.schemas import NOTE
from rekrutin.config import load_config, load_features, read_shared

from .conftest import VALID, model_info, write_model

RESPONSE_SCHEMA = json.loads(read_shared("schemas/prediction-response.schema.json"))


def predict(client: TestClient, body: object) -> dict:
    return client.post("/predict", json=body).json()


def test_health_reports_the_loaded_model(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "modelVersion": "3"}


def test_the_model_endpoint_gives_the_metadata_and_the_feature_definitions(
    client: TestClient,
) -> None:
    body = client.get("/model").json()

    assert body["features"] == json.loads(read_shared("features.json"))["features"]
    assert body["model"]["threshold"] == 0.4
    assert body["model"]["runId"] == "0123456789abcdef"


def test_a_valid_candidate_gets_a_full_explained_answer(
    client: TestClient, trained_pipeline: Pipeline
) -> None:
    response = client.post("/predict", json=VALID)
    body = response.json()

    assert response.status_code == 200
    assert list(body) == RESPONSE_SCHEMA["required"]
    row = pd.DataFrame(
        [
            {
                name: VALID[key]
                for name, key in zip(load_features().names, load_features().keys, strict=True)
            }
        ]
    )
    assert body["probability"] == pytest.approx(
        trained_pipeline.predict_proba(row)[0, 1], abs=1e-12
    )
    assert body["prediction"] == int(body["probability"] >= 0.4)
    assert body["label"] == ("hired" if body["prediction"] else "not_hired")
    assert body["threshold"] == 0.4
    assert len(body["topFeatures"]) == load_config().explain_top_k
    assert set(body["topFeatures"][0]) == {"feature", "label", "value", "effect", "direction"}
    assert body["model"] == {
        "version": "3",
        "runId": "0123456789abcdef",
        "name": "RekrutIn",
        "algorithm": "Logistic Regression",
    }
    assert body["note"] == NOTE


def test_every_answer_carries_the_recommendation_note(client: TestClient) -> None:
    for strategy in (1, 2, 3):
        assert predict(client, VALID | {"recruitmentStrategy": strategy})["note"] == NOTE


def test_the_same_candidate_gets_the_same_answer(client: TestClient) -> None:
    assert predict(client, VALID) == predict(client, VALID)


def test_values_at_the_edges_of_every_range_are_accepted(client: TestClient) -> None:
    lowest = {
        feature.key: feature.min if feature.is_numeric else feature.values[0]
        for feature in load_features().features
    }
    highest = {
        feature.key: feature.max if feature.is_numeric else feature.values[-1]
        for feature in load_features().features
    }
    integers = {f.key for f in load_features().features if f.type != "float"}

    for body in (lowest, highest):
        body = {key: int(value) if key in integers else value for key, value in body.items()}
        assert client.post("/predict", json=body).status_code == 200


INVALID = [
    ({key: value for key, value in VALID.items() if key != "age"}, "age", "Age is missing"),
    (VALID | {"age": 51}, "age", "Age is too high"),
    (VALID | {"experienceYears": -1}, "experienceYears", "Years of experience is too low"),
    (VALID | {"educationLevel": 5}, "educationLevel", "not one of the allowed options"),
    (VALID | {"skillScore": "high"}, "skillScore", "Skill score must be a whole number. "),
    (VALID | {"interviewScore": 80.5}, "interviewScore", "without decimals"),
    (VALID | {"gender": True}, "gender", "Gender is not one of the allowed options"),
    (VALID | {"distanceFromCompany": "far"}, "distanceFromCompany", "must be a number"),
    (VALID | {"name": "Budi"}, "name", "not one of the candidate's details"),
    ([VALID], None, "must be a JSON object"),
]


@pytest.mark.parametrize(("body", "field", "words"), INVALID)
def test_invalid_details_are_rejected_with_a_message_in_words(
    client: TestClient, body: object, field: str | None, words: str
) -> None:
    response = client.post("/predict", json=body)
    errors = response.json()["errors"]

    assert response.status_code == 422
    assert [error["field"] for error in errors] == [field]
    assert words in errors[0]["message"]
    assert response.json()["detail"] == errors[0]["message"]


def test_a_body_that_is_not_json_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/predict", content="age=30", headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "The request is not valid JSON."


def test_several_problems_are_all_listed(client: TestClient) -> None:
    response = client.post("/predict", json=VALID | {"age": 10, "skillScore": 101})

    assert response.json()["detail"] == "2 details need correcting."
    assert {error["field"] for error in response.json()["errors"]} == {"age", "skillScore"}


def test_the_service_refuses_a_model_from_another_scikit_learn_version(
    trained_pipeline: Pipeline, reference: dict[str, float], tmp_path: Path
) -> None:
    folder = write_model(tmp_path, trained_pipeline, model_info(reference, sklearnVersion="0.0"))

    with pytest.raises(RuntimeError, match="scikit-learn 0.0"), TestClient(create_app(folder)):
        pass


def test_the_committed_model_starts_the_service() -> None:
    folder = Path(__file__).resolve().parents[2] / "models"
    if not (folder / "model.pkl").exists():
        pytest.skip("no exported model yet")

    with TestClient(create_app(folder)) as client:
        body = predict(client, VALID)

    assert body["note"] == NOTE
    assert body["model"]["name"] == load_config().mlflow.registered_model
