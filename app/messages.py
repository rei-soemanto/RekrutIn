from rekrutin.config import Feature, load_features

UNITS = {"years": "year", "companies": "company"}
NOT_A_NUMBER = {"int_type", "int_parsing", "int_from_float", "float_type", "float_parsing"}
NOT_AN_OBJECT = {"model_type", "model_attributes_type", "dict_type"}


def describe(error: dict) -> dict[str, str | None]:
    location = [part for part in error.get("loc", ()) if part != "body"]
    field = str(location[0]) if location and error.get("type") != "json_invalid" else None
    kind = error.get("type", "")
    if kind == "int_type" and isinstance(error.get("input"), float):
        kind = "int_from_float"
    return {"field": field, "message": _message(field, kind)}


def _message(field: str | None, kind: str) -> str:
    if field is None:
        if kind == "json_invalid":
            return "The request is not valid JSON."
        if kind == "missing":
            return "The request is empty. Send the candidate's details as a JSON object."
        if kind in NOT_AN_OBJECT:
            return "The request must be a JSON object with the candidate's details."
        return "The request could not be read."
    features = {feature.key: feature for feature in load_features().features}
    if field not in features:
        return f"{field} is not one of the candidate's details. Remove it."
    feature = features[field]
    advice = _advice(feature)
    if kind == "missing":
        return f"{feature.label} is missing. {advice}"
    if not feature.is_numeric:
        return f"{feature.label} is not one of the allowed options. {advice}"
    if kind == "int_from_float" and feature.type == "integer":
        return f"{feature.label} must be a whole number, without decimals. {advice}"
    if kind == "int_type" and feature.type == "integer":
        return f"{feature.label} must be a whole number. {advice}"
    if kind in NOT_A_NUMBER or kind == "finite_number":
        return f"{feature.label} must be a number. {advice}"
    if kind in {"greater_than_equal", "greater_than"}:
        return f"{feature.label} is too low. {advice}"
    if kind in {"less_than_equal", "less_than"}:
        return f"{feature.label} is too high. {advice}"
    return f"{feature.label} is not valid. {advice}"


def _advice(feature: Feature) -> str:
    if not feature.is_numeric:
        options = ", ".join(f"{item.value} ({item.label})" for item in feature.categories)
        return f"Choose one of {options}."
    kind = "whole number" if feature.type == "integer" else "number"
    unit = f" {feature.unit}" if feature.unit else ""
    decimals = ", decimals allowed" if feature.type == "float" else ""
    return f"Enter a {kind} from {feature.min:g} to {feature.max:g}{unit}{decimals}."
