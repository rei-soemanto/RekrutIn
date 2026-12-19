import json
from typing import Annotated, Literal

import pandas as pd
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, create_model
from pydantic.alias_generators import to_camel, to_snake
from pydantic_core import PydanticCustomError

from rekrutin.config import Feature, load_config, load_features, read_shared

NOTE = json.loads(read_shared("schemas/prediction-response.schema.json"))["properties"]["note"][
    "const"
]


class ApiModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")


class CandidateFields(ApiModel):
    def to_frame(self) -> pd.DataFrame:
        values = self.model_dump(by_alias=True)
        features = load_features().features
        row = pd.DataFrame([{feature.name: values[feature.key] for feature in features}])
        return row.astype({feature.name: _dtype(feature) for feature in features})


def _dtype(feature: Feature) -> str:
    return "float64" if feature.type == "float" else "int64"


def _whole_number(value: object) -> object:
    if type(value) is not int:
        raise PydanticCustomError("int_type", "Input should be a valid integer")
    return value


def _field(feature: Feature) -> object:
    if feature.type == "float":
        return Annotated[
            float, Field(strict=True, ge=feature.min, le=feature.max, allow_inf_nan=False)
        ]
    if feature.type == "integer":
        return Annotated[int, Field(strict=True, ge=int(feature.min), le=int(feature.max))]
    return Annotated[Literal[tuple(feature.values)], BeforeValidator(_whole_number)]


PredictionRequest = create_model(
    "PredictionRequest",
    __base__=CandidateFields,
    **{to_snake(feature.key): (_field(feature), ...) for feature in load_features().features},
)

FeatureKey = Literal[tuple(load_features().keys)]


class FeatureEffectOut(ApiModel):
    feature: FeatureKey
    label: str = Field(min_length=1)
    value: float
    effect: float = Field(ge=0, le=1)
    direction: Literal["raises", "lowers", "none"]


class ModelOut(ApiModel):
    version: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    algorithm: str = Field(min_length=1)


class PredictionResponse(ApiModel):
    prediction: Literal[0, 1]
    label: Literal["hired", "not_hired"]
    probability: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    top_features: list[FeatureEffectOut] = Field(
        min_length=load_config().explain_top_k, max_length=load_config().explain_top_k
    )
    model: ModelOut
    note: Literal[NOTE]
