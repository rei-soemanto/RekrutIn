import pandas as pd


def test_sample_has_ten_features_and_the_target(sample_frame: pd.DataFrame) -> None:
    assert list(sample_frame.columns) == [
        "Age",
        "Gender",
        "EducationLevel",
        "ExperienceYears",
        "PreviousCompanies",
        "DistanceFromCompany",
        "InterviewScore",
        "SkillScore",
        "PersonalityScore",
        "RecruitmentStrategy",
        "HiringDecision",
    ]


def test_sample_has_both_decisions_and_no_missing_values(sample_frame: pd.DataFrame) -> None:
    assert set(sample_frame["HiringDecision"]) == {0, 1}
    assert not sample_frame.isna().any().any()
