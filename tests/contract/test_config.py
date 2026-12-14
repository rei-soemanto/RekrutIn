import pandas as pd
import pytest
from pydantic import ValidationError

from rekrutin.config import Config, Feature, load_config, load_features


def test_feature_names_and_target_match_the_dataset_columns(sample_frame: pd.DataFrame) -> None:
    features = load_features()

    assert [*features.names, features.target.name] == list(sample_frame.columns)


def test_feature_keys_are_the_camel_case_names() -> None:
    for feature in load_features().features:
        assert feature.key == feature.name[0].lower() + feature.name[1:]


def test_age_groups_cover_the_whole_age_range() -> None:
    age = next(feature for feature in load_features().features if feature.name == "Age")
    edges = load_config().age_groups

    assert edges[0] == age.min
    assert edges[-1] == age.max + 1


def test_config_has_a_grid_for_each_of_the_five_models() -> None:
    grids = load_config().grids

    assert list(grids) == ["logistic", "tree", "forest", "xgboost", "svm"]
    assert all(values for grid in grids.values() for values in grid.values())


def test_grid_values_keep_their_types() -> None:
    grids = load_config().grids

    assert grids["tree"]["max_depth"] == [3, 5, 7, 10, None]
    assert all(isinstance(value, int) for value in grids["forest"]["n_estimators"])


def test_split_ratios_that_do_not_add_up_are_rejected() -> None:
    settings = load_config().model_dump()
    settings["split"]["test"] = 0.2

    with pytest.raises(ValidationError, match="add up to 1"):
        Config.model_validate(settings)


def test_a_numeric_feature_without_a_range_is_rejected() -> None:
    with pytest.raises(ValidationError, match="needs a min below its max"):
        Feature(name="Age", key="age", label="Age", hint="Enter the age.", type="integer", step=1)
