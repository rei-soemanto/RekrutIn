from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from rekrutin.config import Feature, load_features

PREPROCESS = "preprocess"
CLASSIFY = "classify"


def build_preprocessor(
    features: list[Feature] | None = None, drop: tuple[str, ...] = ()
) -> ColumnTransformer:
    definitions = load_features().features if features is None else features
    unknown = set(drop) - {feature.name for feature in definitions}
    if unknown:
        raise ValueError(f"cannot drop {', '.join(sorted(unknown))}: not a defined feature")
    kept = [feature for feature in definitions if feature.name not in drop]
    categories = [feature for feature in kept if feature.type == "category"]
    encoder = OneHotEncoder(
        categories=[feature.values for feature in categories],
        handle_unknown="ignore",
        sparse_output=False,
    )
    parts = [
        ("scaled", StandardScaler(), [feature.name for feature in kept if feature.is_numeric]),
        ("one_hot", encoder, [feature.name for feature in categories]),
        ("binary", "passthrough", [feature.name for feature in kept if feature.type == "binary"]),
    ]
    return ColumnTransformer(
        [part for part in parts if part[2]], remainder="drop", verbose_feature_names_out=False
    )


def build_pipeline(estimator: BaseEstimator, drop: tuple[str, ...] = ()) -> Pipeline:
    return Pipeline([(PREPROCESS, build_preprocessor(drop=drop)), (CLASSIFY, estimator)])
