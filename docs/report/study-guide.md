# Demo and test guide

How to run the demo, and how to answer questions about the training runs. Every member should be able to open any run in the MLflow web interface and explain it. The numbers below come from the final run; the full write-up is in [report.md](report.md), and [../mlflow.md](../mlflow.md) explains how to find and read runs.

## Before the test

1. Use the computer with the official MLflow store: `mlflow.db` and `mlartifacts/` from the final run. A copy is zipped on the team drive. To use it on another computer, unzip it into the repository root, so that `mlflow.db` and `mlartifacts/` sit next to `pyproject.toml`.
2. Start MLflow and leave the terminal open:

   ```bash
   uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5050 --workers 1
   ```

   Open http://127.0.0.1:5050, switch from **GenAI** to **Model training** at the top left, and open **rekrutin-hiring**. It should list 16 runs.
3. Start Docker Desktop, then build and run the service:

   ```bash
   docker build -t rekrutin .
   docker run --rm -p 7860:7860 rekrutin
   ```

   Open http://localhost:7860. http://localhost:7860/health should answer `ok` with model version 1.
4. Keep `docs/report/rekrutin-final-run.html` open in a browser tab. It is the notebook with all its outputs, so it works even if something fails to start.

Do not run the notebook again on the official store before the test. It would add a second set of runs, and the test scores would be tagged `test_reuse=true`.

## The demo, about five minutes

| Step | Show | Say |
|---|---|---|
| 1 | The form at http://localhost:7860 | A recruiter enters ten attributes. Above every field it says what to enter, and the dropdowns explain every option. There is no name or ID field. |
| 2 | Type 120 as the interview score | Every value outside its limits is caught with a message in words. The API checks the same limits from the same file, `shared/features.json`. |
| 3 | Open the **Education level** list | The dataset has two types of bachelor's degree and does not explain the difference. We give an Indonesian example for each, D4 and S1, which are at the same level. This is our interpretation; the proof is [below](#proof-the-two-bachelors-options). |
| 4 | Fill in a candidate and send | The result page shows the recommendation, the probability against the threshold of 0.37, the three features that mattered most, and the note that a person decides. |
| 5 | The line "Model v1 · Random Forest · run c1b5012" on the result page | This is the registered model and the run it came from. Now we follow it back in MLflow. |
| 6 | MLflow: **Model registry**, **RekrutIn**, version 1 | Version 1 came from the run `select-forest-final`. |
| 7 | Open `select-forest-final` | Its parameters, its test metrics (F1 0.853, ROC-AUC 0.936), its tags, and the artifacts: charts, the selection table, the checks and the fairness tables. |
| 8 | The **Runs** page, all 16 runs | Every run behind the model: the data report, the baseline, 10 tuning runs, 2 threshold runs, the selection and the run without gender and age. |

Two candidates from the test rows, with clear reasons:

| | Recommended (test row 0) | Not recommended (test row 28) |
|---|---|---|
| Age, gender | 26, Female | 47, Female |
| Education | Bachelor's (type 2) | Master's |
| Experience, previous companies | 0 years, 3 | 1 year, 2 |
| Distance | 26.8 km | 16.3 km |
| Interview, skill, personality | 48, 78, 91 | 38, 88, 86 |
| Strategy | Aggressive | Moderate |
| Result | 0.945; strategy, personality and skill raise it | 0.176; the 1 year of experience lowers it most |

Both were actually decided this way. Showing them does not change any score: the test evaluation is the logged run, not the page.

## Proof: the two Bachelor's options

Open these if someone asks where "type 1" and "type 2" come from, or why D4 and S1 are the examples.

**1. The dataset names the two types and explains nothing more.** The [Kaggle data card](https://www.kaggle.com/datasets/rabieelkharoua/predicting-hiring-decisions-in-recruitment-data), under "Education Level", says:

> - 1: Bachelor's (Type 1)
> - 2: Bachelor's (Type 2)
> - 3: Master's
> - 4: PhD

**2. D4 and S1 are at the same level in Indonesia.** [Presidential Regulation 8 of 2012 (Perpres 8/2012)](https://pika.ugm.ac.id/wp-content/uploads/sites/1698/2022/08/Peraturan-Presiden-No-8-Tahun-2012-Kerangka-Kualifikasi-Nasional-Indonesia.pdf) on the national qualification framework (KKNI), article 5, page 4:

> e. lulusan Diploma 3 paling rendah setara dengan jenjang 5;
>
> f. lulusan Diploma 4 atau Sarjana Terapan dan Sarjana paling rendah setara dengan jenjang 6;

In English: Diploma 3 graduates are at least level 5; Diploma 4 or applied bachelor's graduates, and bachelor's graduates, are at least level 6.

![Article 5 of Perpres 8/2012](images/kkni-article-5.png)

**3. The data treats the two types almost the same.** 70 of 307 type 1 candidates were hired (22.8%) and 173 of 740 type 2 candidates (23.4%). The difference is not significant (Fisher's exact test, p = 0.87).

What to answer:

- **Does the dataset say type 1 is D4?** No. The match is our interpretation, chosen because D4 and S1 are two kinds of bachelor's degree at one level. S1 is given to type 2 because it is the larger group.
- **Why not SMA/SMK or D3 for type 1?** Neither is a bachelor's degree: article 5 puts secondary school at level 2 and D3 at level 5. The data also does not show type 1 as a lower level.
- **Does it change a prediction?** No. Only the text on the form changed; the model still receives 1 or 2.

## Hard questions about the data

Short answers to say out loud. Agree about the data, then show the workflow.

**What is the difference between Bachelor's type 1 and type 2?**

> "The dataset does not explain it. We give D4 and S1 as examples because they are at the same level in Indonesia. That match is our interpretation."

The sources are in [the section above](#proof-the-two-bachelors-options).

**Why does a candidate with 0 years of experience have 1 to 5 previous companies?**

> "The data is synthetic, and its columns look independently generated, so some combinations are unrealistic. We kept the data unchanged."

The numbers, if asked: 98 of the 1,500 candidates have 0 years of experience, and all of them have at least 1 previous company, because 1 is the lowest value in the dataset. The correlation between experience and previous companies is 0.02, which is close to none. The first demo candidate (test row 0) has 0 years and 3 companies, so expect this question there.

**So your project is nonsense and unrealistic?**

> "The data is unrealistic, and our proposal says so: the model cannot be used for real hiring without retraining on real data. The goal of the project is the full MLOps cycle: tracked training, a fair comparison of models, one honest test, a versioned model and a tested deployment. All of that works."

Then show it: the run id on the result page, that run in MLflow, and the tuning run behind it.

**Why don't you find a realistic dataset and use it for your app?**

> "Real hiring data with real decisions is very hard to get, because applicant records are private. We needed public, licensed data with a clear hired or not hired label. With real data from a company, we would update the feature definitions, retrain, check fairness again and redeploy."

Two sources to show:

- [Synthetic CVs to build and test fairness-aware hiring tools](https://arxiv.org/abs/2508.21179) (2025): its authors say that suitable CV datasets for research on hiring bias "do not exist", so they built 1,730 synthetic CVs.
- [FairJob](https://arxiv.org/abs/2407.03059) (2024): a real dataset, but about job recommendations in advertising, not about who gets hired.

Say "very hard to get", never "impossible". If the lecturer says we could have looked harder, agree: we chose this dataset for its clear label, open licence and lack of personal data, and the price is realism.

**Then what does F1 0.853 prove?**

> "That the model learned the patterns in this dataset and holds up on rows it never saw. The majority baseline scores 0. It does not prove that it works at a real company."

**Would you deploy this in a real company?**

> "No. It needs real data first, and it misses our fairness target: the recall gap is 0.208 against 0.10. That is why every result says that a person makes the final decision."

## How `model.pkl` links to its run

1. The notebook's run `select-forest-final` trains the chosen model and logs it.
2. `export.export` registers that logged model as `RekrutIn` version 1. It then writes `models/model.pkl` and `models/model.json`, and checks that the pickle gives exactly the same probabilities as the registered version.
3. `models/model.json` holds the version (1), the run id (`c1b50120544e44a6a4ebbdafd9b4dd8d`), the threshold (0.37), the features and the scikit-learn and XGBoost versions.
4. The Docker image contains `model.pkl` and `model.json`. The app loads the pickle once at start-up and refuses to start if the library versions differ.
5. Every answer carries the model version, so a result on the page can be traced back: page, version 1, `select-forest-final`, `threshold-forest-tuned` (`selected_run` parameter), `tune-forest-default` (`base_run` parameter).

## The runs, one line each

| Run | What to say |
|---|---|
| `data-report-eda-v1` | The data check (1,500 rows, 0 issues) and the charts. It trains no model. |
| `baseline-majority-default` | Always says "not hired": 68.9% accurate on validation, F1 0. The reason we compare F1, not accuracy. |
| `tune-<model>-default` | GridSearchCV with stratified 5-fold cross-validation on the training rows, F1 as the score. `candidates` says how many settings were tried. |
| `tune-<model>-balanced` | The same, with balanced class weights (XGBoost: `scale_pos_weight` 2.2209). It helped only SVM. |
| `threshold-forest-tuned` | Random Forest with the threshold 0.37, chosen on the validation rows: validation F1 0.882, the best of all runs. |
| `threshold-xgboost-tuned` | XGBoost with the threshold 0.27: validation F1 0.879, a close second. |
| `select-forest-final` | The chosen model trained on training plus validation rows and scored once on the test rows. Registered as version 1. |
| `fairness-forest-no-gender-age` | The chosen model without gender and age, compared on the validation rows: F1 0.868 against 0.882, gender gap 0.075 against 0.100. |

## Questions to practise

Each member should be ready for all of these, and first of all for their own part.

### Data and split

1. **Where does the data come from?** Kaggle, "Predicting Hiring Decisions in Recruitment Data" by Rabie El Kharoua, CC BY 4.0. 1,500 synthetic candidates.
2. **What did the check find?** Nothing wrong: no missing values, no duplicates, every value in its range. Open `data-report-eda-v1`.
3. **Why is the split stratified?** Only 31% were hired. Stratifying keeps that share the same in the training (31.05%), validation (31.11%) and test (30.67%) rows, so each part represents the data.
4. **Why is the split fixed?** Every model is compared on the same validation rows, and the test rows are never seen during training. The tags `data_version` and `split_seed` show that every run used the same split.
5. **What if the test rows leaked into training?** The test score would be too high, because the model would be scored on rows it had learned. We could no longer tell how it does on new candidates.
6. **Which feature matters most in the data?** Recruitment strategy: 71.7% hired with Aggressive against about 14% for the other two.

### Preprocessing and tuning

7. **What does the preprocessing do?** It scales the seven number columns with StandardScaler, one-hot encodes education level and recruitment strategy, and leaves gender as 0 or 1: 15 columns in all.
8. **Why is it inside the pipeline?** It is fitted on training rows only, again inside every cross-validation fold, so no information from validation or test rows leaks in. The pickle then prepares new input the same way.
9. **What is cross-validation here?** The training rows are split into 5 folds. Each setting is trained on 4 and scored on the fifth, five times. The mean F1 (`cv_f1`) picks the best setting.
10. **What does class weighting do?** It makes a mistake on a hired candidate count more during training, because hired candidates are fewer.
11. **What is the threshold?** The probability at which a candidate counts as hired. It is 0.5 by default; 0.37 gave the best F1 on the validation rows, and the model finds more hired candidates.

### Selection and test

12. **Why Random Forest?** It has the highest validation F1, 0.882, with its threshold. XGBoost was within the 0.01 margin, but the rule prefers the simpler model.
13. **Is it better than Logistic Regression?** Yes: validation F1 0.882 against 0.806 for `tune-logistic-default` (check 2).
14. **What does the test score mean against the baseline?** F1 0.853 and ROC-AUC 0.936 against 0 and 0.5. The model finds 58 of the 69 hired candidates, and 58 of the 67 it recommends were hired. The baseline is 69% accurate but finds none.
15. **Why is the test F1 lower than the validation F1?** The validation rows were used to choose the model and threshold, so their score is slightly optimistic. The test rows played no part in any choice.
16. **Why do most runs have no test metrics?** The test rows are used once, for the chosen model, so the score stays honest.
17. **Which targets were met?** 4 of 5 checks: F1 at least 0.80, ROC-AUC at least 0.85, above the baseline, better than Logistic Regression. The fairness gap was not met.

### Fairness and explanation

18. **What is the fairness result?** On the test rows, recall is 0.943 for women and 0.735 for men, a gap of 0.208 against the target of 0.10. Between age groups the gap is 0.188 (40 to 50 is lowest). Not met, and reported.
19. **Why is the gap so large?** The groups are small: about 35 hired candidates per gender, so each missed candidate moves recall by about 3 points. The model missed 2 hired women and 9 hired men. On the validation rows the gap was 0.100. The model itself barely uses gender.
20. **What happens without gender and age?** Validation F1 drops a little (0.882 to 0.868) and the gender gap narrows (0.100 to 0.075); the age group gap stays 0.147.
21. **How does the explanation work?** Each feature in turn is set to a typical value (median or most common option), and the change in the probability is measured. The three largest changes are shown, with whether each raised or lowered it.

### Page and Docker

22. **What does the API return?** The recommendation, the probability, the threshold, the three features, the model version and the note that a person decides.
23. **How is invalid input handled?** The form catches it first. The API rejects it again with status 422 and a message in words, including any extra field such as a name.
24. **What is in the Docker image?** `python:3.11-slim`, the pinned runtime packages, the app, the package, the shared files and the model. It runs as a user without root rights on port 7860, with a health check.
25. **How do we know the container gives the notebook's answers?** The 20 deployment cases: 14 valid ones give the same probability to 6 decimals, 6 invalid ones are rejected, and every answer comes back in under 1 s.
26. **Why only our own pickle?** Unpickling runs code. The service loads only `models/model.pkl`, baked into the image, and never a file from a user or the internet.
