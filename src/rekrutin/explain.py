from dataclasses import dataclass
from typing import Literal

import pandas as pd
from sklearn.pipeline import Pipeline

from rekrutin.config import load_features

NO_CHANGE = 1e-9

Direction = Literal["raises", "lowers", "none"]


@dataclass(frozen=True)
class FeatureEffect:
    feature: str
    label: str
    value: float
    effect: float
    direction: Direction


def reference_values(X_train: pd.DataFrame) -> dict[str, float]:
    reference = {}
    for feature in load_features().features:
        column = X_train[feature.name]
        if not feature.is_numeric:
            typical = float(column.mode().min())
        elif feature.type == "integer":
            typical = float(round(column.median()))
        else:
            typical = float(column.median())
        reference[feature.name] = typical
    return reference


def top_features(
    pipeline: Pipeline, row: pd.DataFrame, reference: dict[str, float], k: int
) -> list[FeatureEffect]:
    if len(row) != 1:
        raise ValueError("top_features explains one candidate at a time")
    features = load_features().features
    candidate = row.iloc[0]
    values = candidate.to_dict()
    swapped = pd.DataFrame(
        [values | {feature.name: reference[feature.name]} for feature in features],
        columns=row.columns,
    ).astype(row.dtypes.to_dict())
    own = float(pipeline.predict_proba(row)[0, 1])
    changes = own - pipeline.predict_proba(swapped)[:, 1]
    effects = [
        FeatureEffect(
            feature=feature.key,
            label=feature.label,
            value=float(candidate[feature.name]),
            effect=min(abs(float(change)), 1.0),
            direction=_direction(float(change)),
        )
        for feature, change in zip(features, changes, strict=True)
    ]
    return sorted(effects, key=lambda effect: effect.effect, reverse=True)[:k]


def _direction(change: float) -> Direction:
    if change > NO_CHANGE:
        return "raises"
    if change < -NO_CHANGE:
        return "lowers"
    return "none"
