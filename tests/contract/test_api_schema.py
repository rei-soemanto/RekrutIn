import json

from app.schemas import PredictionRequest, PredictionResponse
from rekrutin.config import read_shared

KEYS = ("type", "minimum", "maximum", "enum")


def read_schema(name: str) -> dict:
    return json.loads(read_shared(f"schemas/{name}.schema.json"))


def test_the_request_model_mirrors_the_request_schema() -> None:
    shared = read_schema("prediction-request")
    generated = PredictionRequest.model_json_schema(by_alias=True)

    assert list(generated["properties"]) == list(shared["properties"])
    assert generated["required"] == shared["required"]
    assert generated["additionalProperties"] is False
    for key, expected in shared["properties"].items():
        actual = {
            name: value for name, value in generated["properties"][key].items() if name in KEYS
        }
        assert actual == expected, key


def test_the_response_model_mirrors_the_response_schema() -> None:
    shared = read_schema("prediction-response")
    generated = PredictionResponse.model_json_schema(by_alias=True)

    assert list(generated["properties"]) == list(shared["properties"])
    assert generated["required"] == shared["required"]
    assert generated["properties"]["note"]["const"] == shared["properties"]["note"]["const"]
    items = generated["$defs"]["FeatureEffectOut"]["properties"]
    assert list(items) == list(shared["properties"]["topFeatures"]["items"]["properties"])
    assert (
        items["feature"]["enum"]
        == shared["properties"]["topFeatures"]["items"]["properties"]["feature"]["enum"]
    )
