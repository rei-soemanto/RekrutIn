import json
import os
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pytest
from pydantic import ValidationError

from app.main import LoadedModel, load_model
from app.schemas import NOTE, PredictionRequest

CASES = json.loads((Path(__file__).parent / "cases.json").read_text(encoding="utf-8"))["cases"]
VALID = [case for case in CASES if case["kind"] == "valid"]
INVALID = [case for case in CASES if case["kind"] == "invalid"]
BASE_URL = os.environ.get("REKRUTIN_URL", "http://localhost:7860").rstrip("/")
MOST_SECONDS = 1.0
DECIMALS = 6


def send(body: object) -> tuple[int, dict, float]:
    request = Request(
        f"{BASE_URL}/predict",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=10) as response:
            status, text = response.status, response.read()
    except HTTPError as error:
        status, text = error.code, error.read()
    return status, json.loads(text), time.perf_counter() - started


@pytest.fixture(scope="module")
def service() -> str:
    try:
        with urlopen(f"{BASE_URL}/health", timeout=3) as response:
            return json.loads(response.read())["modelVersion"]
    except (URLError, OSError):
        pytest.skip(f"no RekrutIn service at {BASE_URL}; start it with docker run first")


@pytest.fixture(scope="module")
def notebook_model() -> LoadedModel:
    return load_model()


def test_there_are_twenty_cases_of_the_planned_kinds() -> None:
    assert len(CASES) == 20
    assert sum(case["source"].startswith("test row") for case in VALID) == 12
    assert sum(case["id"].startswith("edge") for case in VALID) == 2
    assert len(INVALID) == 6
    assert len({case["id"] for case in CASES}) == 20


def test_valid_cases_pass_the_schema_and_invalid_ones_do_not() -> None:
    for case in VALID:
        PredictionRequest.model_validate(case["candidate"])
    for case in INVALID:
        with pytest.raises(ValidationError):
            PredictionRequest.model_validate(case["candidate"])


@pytest.mark.parametrize("case", VALID, ids=[case["id"] for case in VALID])
def test_a_valid_case_matches_the_notebook_model(
    case: dict, service: str, notebook_model: LoadedModel
) -> None:
    row = PredictionRequest.model_validate(case["candidate"]).to_frame()
    expected = float(notebook_model.pipeline.predict_proba(row)[0, 1])

    status, body, seconds = send(case["candidate"])

    assert status == 200
    assert round(body["probability"], DECIMALS) == round(expected, DECIMALS)
    assert body["prediction"] == int(expected >= notebook_model.info.threshold)
    assert body["model"]["version"] == notebook_model.info.version == service
    assert body["model"]["runId"] == notebook_model.info.run_id
    assert len(body["topFeatures"]) == 3
    assert body["note"] == NOTE
    assert seconds < MOST_SECONDS


@pytest.mark.parametrize("case", INVALID, ids=[case["id"] for case in INVALID])
def test_an_invalid_case_is_rejected_with_a_message(case: dict, service: str) -> None:
    status, body, seconds = send(case["candidate"])

    assert status == 422
    assert case["field"] in [error["field"] for error in body["errors"]]
    assert all(error["message"] for error in body["errors"])
    assert seconds < MOST_SECONDS
