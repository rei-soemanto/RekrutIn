import json

from rekrutin.config import Feature, load_config, load_features, read_shared


def read_schema(name: str) -> dict:
    return json.loads(read_shared(f"schemas/{name}.schema.json"))


def expected_property(feature: Feature) -> dict:
    if feature.is_numeric:
        schema_type = "number" if feature.type == "float" else "integer"
        return {"type": schema_type, "minimum": feature.min, "maximum": feature.max}
    return {"type": "integer", "enum": feature.values}


def test_request_has_the_same_fields_and_ranges_as_the_features() -> None:
    features = load_features().features
    request = read_schema("prediction-request")

    assert request["properties"] == {
        feature.key: expected_property(feature) for feature in features
    }
    assert list(request["properties"]) == [feature.key for feature in features]


def test_request_needs_every_field_and_allows_no_others() -> None:
    request = read_schema("prediction-request")

    assert request["required"] == load_features().keys
    assert request["additionalProperties"] is False


def test_response_explains_itself_with_the_configured_number_of_features() -> None:
    response = read_schema("prediction-response")
    top_features = response["properties"]["topFeatures"]

    assert response["required"] == list(response["properties"])
    assert top_features["minItems"] == load_config().explain_top_k
    assert top_features["maxItems"] == load_config().explain_top_k
    assert top_features["items"]["properties"]["feature"]["enum"] == load_features().keys


def test_response_always_carries_the_recommendation_note() -> None:
    response = read_schema("prediction-response")

    assert "note" in response["required"]
    assert response["properties"]["note"]["const"] == (
        "This result is a recommendation to support the recruiter. "
        "The final decision stays with a person. "
        "The model was trained on synthetic data."
    )
