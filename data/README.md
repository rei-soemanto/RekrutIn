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

## The two types of bachelor's degree

The data card does not explain how the two types of bachelor's degree differ. The form gives an Indonesian example for each: an applied degree (D4, Sarjana Terapan) for type 1 and an academic degree (S1, Sarjana) for type 2. **This match is the team's interpretation, not the author's.** It rests on two facts:

- In the data the two types are hired at almost the same rate: 70 of 307 (22.8%) for type 1 and 173 of 740 (23.4%) for type 2. The difference is not significant (Fisher's exact test, p = 0.87), so the data does not show type 1 as a lower level.
- In Indonesia, D4 and S1 are two kinds of degree at the same level. Article 5 of [Presidential Regulation 8 of 2012](https://pika.ugm.ac.id/wp-content/uploads/sites/1698/2022/08/Peraturan-Presiden-No-8-Tahun-2012-Kerangka-Kualifikasi-Nasional-Indonesia.pdf) places both at level 6 of the national qualification framework (KKNI). D3 is at least level 5 and secondary school at least level 2, so neither fits a bachelor's degree.

Which of the two is type 1 cannot be known from the data. S1 is given to type 2 because type 2 is the larger group. The examples change only the text on the form, never the codes, the model or a prediction.

## Known difference from the data card

The data card gives a range of 1 to 50 km for `DistanceFromCompany`, but 34 rows are above 50 km; the largest is 50.99 km. RekrutIn uses a maximum of 51 km, so the model, the API and the form all accept the values that are in the data.
