# Dataset

**Predicting Hiring Decisions in Recruitment Data** by Rabie El Kharoua, published on Kaggle.

| | |
|---|---|
| Source | https://www.kaggle.com/datasets/rabieelkharoua/predicting-hiring-decisions-in-recruitment-data |
| Licence | [Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) |
| Version | 1, last updated 17 June 2024 |
| Downloaded | 14 December 2026 |
| File | `raw/recruitment_data.csv`, unchanged |
| Size | 1,500 rows, 11 columns (10 features and the target `HiringDecision`) |
| Split | `splits/split.json`: 1,050 training, 225 validation and 225 test rows |
| SHA-256 | `282faa349f5e6a817c347209502be41212d2eb2b4985bfd5c45ce3308221f68a` |

The data is synthetic. It was generated for educational purposes and does not describe real candidates or a real company.

## Columns

The meanings and ranges below come from the Kaggle data card, except for the distance (see below). The code reads them from `shared/features.json`.

| Column | Values |
|---|---|
| `Age` | 20 to 50 years |
| `Gender` | 0 male, 1 female |
| `EducationLevel` | 1 bachelor's (type 1), 2 bachelor's (type 2), 3 master's, 4 PhD |
| `ExperienceYears` | 0 to 15 years |
| `PreviousCompanies` | 1 to 5 companies |
| `DistanceFromCompany` | 1 to 51 km |
| `InterviewScore` | 0 to 100 |
| `SkillScore` | 0 to 100 |
| `PersonalityScore` | 0 to 100 |
| `RecruitmentStrategy` | 1 aggressive, 2 moderate, 3 conservative |
| `HiringDecision` | 0 not hired, 1 hired |

The data card does not explain how the two types of bachelor's degree differ.

## Known difference from the data card

The data card gives a range of 1 to 50 km for `DistanceFromCompany`, but 34 rows are above 50 km; the largest is 50.99 km. RekrutIn uses a maximum of 51 km, so the model, the API and the form all accept the values that are in the data.
