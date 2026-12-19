import json
from functools import cache
from itertools import pairwise
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.alias_generators import to_camel

PROJECT_DIR = Path(__file__).resolve().parents[2]
SHARED_DIR = PROJECT_DIR / "shared"
MODELS_DIR = PROJECT_DIR / "models"

GridValue = str | int | float | None


class SharedModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel, populate_by_name=True, extra="forbid", frozen=True
    )


class SplitRatios(SharedModel):
    train: float = Field(gt=0, lt=1)
    validation: float = Field(gt=0, lt=1)
    test: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def ratios_add_up_to_one(self) -> Self:
        if abs(self.train + self.validation + self.test - 1) > 1e-9:
            raise ValueError("the split ratios must add up to 1")
        return self


class MlflowSettings(SharedModel):
    tracking_uri: str
    experiment: str
    registered_model: str


class Targets(SharedModel):
    f1: float = Field(gt=0, le=1)
    roc_auc: float = Field(gt=0, le=1)


class Config(SharedModel):
    seed: int
    split: SplitRatios
    cv_folds: int = Field(ge=2)
    scoring: str
    grids: dict[str, dict[str, list[GridValue]]]
    threshold: float = Field(gt=0, lt=1)
    mlflow: MlflowSettings
    fairness_gap: float = Field(gt=0, lt=1)
    age_groups: list[int] = Field(min_length=2)
    explain_top_k: int = Field(ge=1)
    simpler_model_margin: float = Field(ge=0, lt=1)
    targets: Targets

    @model_validator(mode="after")
    def age_group_edges_increase(self) -> Self:
        if any(low >= high for low, high in pairwise(self.age_groups)):
            raise ValueError("the age group edges must increase")
        return self


class Category(SharedModel):
    value: int
    label: str
    description: str | None = None


class Feature(SharedModel):
    name: str
    key: str
    label: str
    hint: str
    type: Literal["integer", "float", "binary", "category"]
    min: float | None = None
    max: float | None = None
    unit: str | None = None
    step: float | None = None
    categories: list[Category] = []
    labels_confirmed: bool = True

    @model_validator(mode="after")
    def has_a_range_or_categories(self) -> Self:
        if self.is_numeric:
            if self.min is None or self.max is None or self.min >= self.max:
                raise ValueError(f"{self.name} needs a min below its max")
            if self.step is None or self.categories:
                raise ValueError(f"{self.name} needs a step and no categories")
        elif not self.categories or self.min is not None or self.max is not None:
            raise ValueError(f"{self.name} needs categories and no range")
        return self

    @property
    def is_numeric(self) -> bool:
        return self.type in ("integer", "float")

    @property
    def values(self) -> list[int]:
        return [category.value for category in self.categories]


class Target(SharedModel):
    name: str
    values: list[int]


class FeatureSet(SharedModel):
    features: list[Feature]
    target: Target

    @property
    def names(self) -> list[str]:
        return [feature.name for feature in self.features]

    @property
    def keys(self) -> list[str]:
        return [feature.key for feature in self.features]


class ModelInfo(SharedModel):
    version: str
    run_id: str
    model_name: str
    algorithm: str
    threshold: float = Field(gt=0, lt=1)
    features: list[str]
    reference: dict[str, float]
    sklearn_version: str
    xgboost_version: str
    exported_at: str


def read_shared(name: str) -> str:
    return (SHARED_DIR / name).read_text(encoding="utf-8")


@cache
def load_config() -> Config:
    return Config.model_validate(json.loads(read_shared("config.json")))


@cache
def load_features() -> FeatureSet:
    return FeatureSet.model_validate(json.loads(read_shared("features.json")))
