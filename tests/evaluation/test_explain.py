import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from rekrutin.config import load_config, load_features
from rekrutin.explain import reference_values, top_features

NAMES = load_features().names
K = load_config().explain_top_k


@pytest.fixture
def reference(sample_frame: pd.DataFrame) -> dict[str, float]:
    return reference_values(sample_frame[NAMES])


def candidate(reference: dict[str, float], **changes: float) -> pd.DataFrame:
    row = pd.DataFrame([reference | changes])[NAMES]
    return row.astype({name: "int64" for name in NAMES if name != "DistanceFromCompany"})


def test_reference_uses_the_median_of_numbers_and_the_mode_of_categories() -> None:
    X = pd.DataFrame(
        {
            "Age": [20, 21, 30, 31],
            "Gender": [1, 1, 0, 1],
            "EducationLevel": [2, 2, 3, 3],
            "ExperienceYears": [0, 1, 2, 9],
            "PreviousCompanies": [1, 2, 3, 4],
            "DistanceFromCompany": [1.0, 2.0, 3.0, 10.0],
            "InterviewScore": [10, 20, 30, 40],
            "SkillScore": [0, 0, 0, 1],
            "PersonalityScore": [50, 50, 50, 50],
            "RecruitmentStrategy": [3, 1, 1, 3],
        }
    )

    reference = reference_values(X)

    assert reference["DistanceFromCompany"] == 2.5
    assert reference["Age"] == round(25.5)
    assert reference["Gender"] == 1
    assert reference["EducationLevel"] == 2
    assert reference["RecruitmentStrategy"] == 1
    assert list(reference) == NAMES


def test_the_list_has_k_features_largest_effect_first(
    trained_pipeline: Pipeline, reference: dict[str, float]
) -> None:
    row = candidate(reference, InterviewScore=100, SkillScore=95, RecruitmentStrategy=1)

    effects = top_features(trained_pipeline, row, reference, K)

    assert len(effects) == K
    assert [effect.effect for effect in effects] == sorted(
        (effect.effect for effect in effects), reverse=True
    )
    assert all(0 <= effect.effect <= 1 for effect in effects)
    assert effects[0].feature in {"interviewScore", "skillScore", "recruitmentStrategy"}


def test_directions_follow_the_model(
    trained_pipeline: Pipeline, reference: dict[str, float]
) -> None:
    strong = top_features(trained_pipeline, candidate(reference, InterviewScore=100), reference, 1)
    weak = top_features(trained_pipeline, candidate(reference, InterviewScore=0), reference, 1)

    assert (strong[0].feature, strong[0].direction) == ("interviewScore", "raises")
    assert (weak[0].feature, weak[0].direction) == ("interviewScore", "lowers")
    assert strong[0].value == 100
    assert strong[0].label == "Interview score"


def test_a_feature_at_its_reference_value_makes_no_difference(
    trained_pipeline: Pipeline, reference: dict[str, float]
) -> None:
    effects = top_features(trained_pipeline, candidate(reference), reference, len(NAMES))

    assert len(effects) == len(NAMES)
    assert {effect.direction for effect in effects} == {"none"}
    assert {effect.effect for effect in effects} == {0}


def test_the_same_input_gives_the_same_explanation(
    trained_pipeline: Pipeline, reference: dict[str, float]
) -> None:
    row = candidate(reference, SkillScore=12, Age=44)

    assert top_features(trained_pipeline, row, reference, K) == top_features(
        trained_pipeline, row, reference, K
    )


def test_only_one_candidate_is_explained_at_a_time(
    trained_pipeline: Pipeline, reference: dict[str, float]
) -> None:
    rows = pd.concat([candidate(reference)] * 2)

    with pytest.raises(ValueError, match="one candidate"):
        top_features(trained_pipeline, rows, reference, K)
