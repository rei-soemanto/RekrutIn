# RekrutIn: a tracked hiring recommendation model

Final report for the Machine Learning course (IMT010303321), Universitas Ciputra Surabaya.

Team: Rei Putra Soemanto, Nevandio Hera Joevandy, Christian Owen Tengkawan, Nathaniel Michael.

## 1. Introduction

Recruiters make many hiring decisions from the same handful of facts: test scores, experience, education and how the candidate was found. RekrutIn takes ten of these attributes and recommends whether a candidate is likely to be hired. It also shows the probability, the decision threshold and the three attributes that changed the result most. A recruiter fills in a simple web form and gets the result on a separate page.

RekrutIn advises and never decides. Every result carries the note: "This result is a recommendation to support the recruiter. The final decision stays with a person. The model was trained on synthetic data." It has no fields for a name, an email or an ID, and it keeps nothing it receives. The project supports SDG 8 (decent work) and SDG 10 (reduced inequalities). For SDG 10 the model's recall and selection rate are measured per gender and per age group, and every gap is reported.

The course grades the MLOps workflow. Every training run is tracked in MLflow and can be opened in its web interface. The chosen model is exported as a pickle file and served from a Docker container.

| Part | What it is |
|---|---|
| The notebook | `notebooks/rekrutin.ipynb`, one MLflow notebook that runs every experiment; its run with outputs is `docs/report/rekrutin-final-run.html` |
| The package | `src/rekrutin`, all the logic the notebook calls, with pytest tests |
| The tracking | MLflow with a SQLite store: 16 runs in the experiment `rekrutin-hiring` and the registered model `RekrutIn`, version 1 |
| The model | `models/model.pkl` (a scikit-learn Pipeline) and `models/model.json` (its metadata) |
| The service | FastAPI with a form page and a result page, in a Docker image on port 7860 |

## 2. Dataset

The data is "Predicting Hiring Decisions in Recruitment Data" by Rabie El Kharoua, published on Kaggle under CC BY 4.0. It is committed in `data/raw/recruitment_data.csv` with its attribution. It has 1,500 synthetic candidates, each with ten attributes and the hiring decision (1 hired, 0 not hired).

| Feature | Type | Values |
|---|---|---|
| Age | Whole number | 20 to 50 years |
| Gender | Two values | 0 Male, 1 Female |
| Education level | Category | 1 Bachelor's (type 1), 2 Bachelor's (type 2), 3 Master's, 4 PhD |
| Years of experience | Whole number | 0 to 15 |
| Previous companies | Whole number | 1 to 5 |
| Distance from company | Decimal | 1 to 51 km |
| Interview score | Whole number | 0 to 100 |
| Skill score | Whole number | 0 to 100 |
| Personality score | Whole number | 0 to 100 |
| Recruitment strategy | Category | 1 Aggressive, 2 Moderate, 3 Conservative |

The data card names two types of bachelor's degree but does not explain how they differ. The form gives an Indonesian example for each: an applied degree (D4, Sarjana Terapan) for type 1 and an academic degree (S1, Sarjana) for type 2. This match is our interpretation, not the author's. Both degrees are at level 6 of the national qualification framework ([Presidential Regulation 8 of 2012](https://pika.ugm.ac.id/wp-content/uploads/sites/1698/2022/08/Peraturan-Presiden-No-8-Tahun-2012-Kerangka-Kualifikasi-Nasional-Indonesia.pdf), article 5), and in the data the two types are hired at almost the same rate (22.8% and 23.4%; Fisher's exact test, p = 0.87). The examples change only the text on the form, not the model.

The meaning of every code was checked against the Kaggle data card before it went on the page. These definitions live in one file, `shared/features.json`. The data check, the API and the form all read their limits from it.

### What the check found

`data.validate` checks every column against `shared/features.json`: the type, the range or the allowed categories, missing values and duplicate rows. It lists every problem and changes nothing. The dataset passed with 0 issues: 1,500 rows, 11 columns, no missing values, no duplicates and no value outside its range.

### Class balance

![Class balance](images/class-balance.png)

1,035 candidates (69%) were not hired and 465 (31%) were hired. A model that always answers "not hired" is therefore right 69% of the time without finding a single hired candidate. For this reason the models are compared by F1, with recall, precision and ROC-AUC next to it, and never by accuracy alone.

### Which features go with being hired

![Share hired per feature](images/hire-rate-by-feature.png)

| Feature | What the data shows |
|---|---|
| Recruitment strategy | The strongest signal by far: 71.7% of candidates found through the Aggressive strategy were hired, against 13.6% for Moderate and 14.4% for Conservative |
| Education level | More education goes with more hiring: 22.8% and 23.4% for the two Bachelor's types, 45.7% for Master's and 56.6% for PhD |
| Skill, personality and interview scores | Higher scores go with hiring; their correlations with the decision are 0.20, 0.17 and 0.15 |
| Years of experience | A weaker positive link, a correlation of 0.12 |
| Gender | Almost no difference: about 31% of both men and women were hired |

The data is synthetic. The patterns describe how the dataset was generated, not how real companies hire, so the model must not be used for real hiring decisions.

## 3. Data preparation

### One fixed split

The data was split once into training, validation and test rows: 70%, 15% and 15%, with the seed 42 from `shared/config.json`. The split is stratified by the hiring decision, so every part has about the same share of hired candidates.

| Part | Rows | Share hired | Used for |
|---|---|---|---|
| Training | 1,050 | 31.05% | Fitting the models, with cross-validation inside it for tuning |
| Validation | 225 | 31.11% | Comparing the models and choosing the threshold |
| Test | 225 | 30.67% | One honest score for the chosen model, used once |

The row numbers are saved in `data/splits/split.json` with a hash of the dataset. `data.load_split` refuses a split made from another version of the data. Every run loads this same split, and every run is tagged with `data_version` and `split_seed`, so it can be shown in MLflow that all runs used the same data and the same split.

### Preprocessing inside the pipeline

Every model is a scikit-learn Pipeline. Its first step is a ColumnTransformer:

| Columns | Step |
|---|---|
| Age, experience, previous companies, distance, interview, skill and personality scores | StandardScaler |
| Education level, recruitment strategy | OneHotEncoder (they are categories, so they are never scaled) |
| Gender | Passed through as 0 or 1 |

This gives 15 columns. Because the preprocessing is part of the pipeline, it is fitted on training rows only, and inside cross-validation it is fitted again on each training fold. The scaler never sees the validation or test rows, so they cannot leak into training. The saved pickle holds the preprocessing and the classifier together, so the service prepares a new candidate exactly as the training rows were prepared.

## 4. MLOps workflow and MLflow tracking

### The workflow

1. The notebook checks and explores the data and logs the data report as its own run.
2. It trains the majority-class baseline, then tunes five models twice each and picks a better threshold for the two best. Every one of these is an MLflow run.
3. It reads those runs back from MLflow and chooses the best one by validation F1.
4. The chosen model is trained again on the training and validation rows and evaluated once on the test rows, in the run `select-forest-final`.
5. That run's model is registered in the Model Registry as `RekrutIn` version 1 and exported as `models/model.pkl` with `models/model.json`. The export checks that the pickle gives exactly the same probabilities as the registered version.
6. The Docker image bakes in `models/model.pkl`. The app loads it once at start-up and refuses to start if the installed scikit-learn or XGBoost version differs from the one in `model.json`.

Every cell of the notebook calls a function from `src/rekrutin`, and every one of those functions has a pytest test. The settings that can be tuned (the seed, split ratios, folds, grids, threshold, fairness target and age groups) are in `shared/config.json`, never in a cell.

### What every run records

![The runs in the MLflow web interface](images/mlflow-runs.png)

The final run of the whole notebook made 16 runs in the experiment `rekrutin-hiring`. Each run is named `<stage>-<model>-<variant>` and has the tags `stage`, `model`, `variant`, `owner`, `data_version` and `split_seed`.

| Stage | Runs | What happens |
|---|---|---|
| `data-report` | 1 | The dataset is checked and summarised; the report and charts are logged, no model is trained |
| `baseline` | 1 | The majority-class baseline |
| `tune` | 10 | Each of the five models tuned with GridSearchCV, once as it is (`default`) and once with balanced class weights (`balanced`) |
| `threshold` | 2 | The two best tuned models with the threshold that gives the best validation F1 |
| `select` | 1 | The chosen model retrained and evaluated once on the test rows; its model is registered |
| `fairness` | 1 | The chosen model trained without gender and age, to compare |

Every run that trains a model logs:

- its parameters: the best settings, the threshold, the class weight, the features, the seed and how many settings were tried;
- its metrics, with a prefix that says which rows were scored (`cv_` for cross-validation, `val_` for validation, `test_` for the test rows);
- its charts and reports: the confusion matrix, the ROC curve, the feature importance and the classification report;
- the model itself, with its preprocessing.

![The select run: metrics and tags](images/mlflow-select-run.png)

The `select` run also logs the table of candidates, the reason for the choice and the evaluation checks.

![The artifacts of the select run](images/mlflow-select-chart.png)

![The evaluation checks logged in the select run](images/mlflow-select-checks.png)

### From the deployed model back to its run

![The registered model](images/mlflow-registry.png)

`models/model.json` holds the registered version (1), the run id of `select-forest-final` (`c1b50120544e44a6a4ebbdafd9b4dd8d`), the threshold (0.37), the features and the library versions. The service reports the same version on `GET /model` and in every answer. In the web interface, **Model registry**, **RekrutIn**, version 1 links to that run, and the run links back to the threshold and tuning runs it came from. `docs/mlflow.md` explains how to open, filter and compare the runs.

## 5. Models

### The baseline

The majority-class baseline (`baseline-majority-default`) always answers "not hired". On the validation rows it is 68.9% accurate, with a recall and an F1 of 0. Every model must beat it, and it shows why accuracy alone misleads.

### Tuning

Five models were tuned with GridSearchCV over the grids in `shared/config.json`, using stratified 5-fold cross-validation on the training rows with F1 as the score. The folds are shuffled with the fixed seed, so a search gives the same result every time.

| Model | Grid | Settings tried |
|---|---|---|
| Logistic Regression | C 0.01 to 100, L1 or L2, liblinear, class weight none or balanced | 20 |
| Decision Tree | depth 3, 5, 7, 10 or none; minimum leaf 1, 5, 10 or 20; gini or entropy | 40 |
| Random Forest | 200 or 400 trees; depth 5, 10 or none; features per split sqrt, 0.5 or all | 18 |
| XGBoost | 100, 200 or 400 trees; learning rate 0.03, 0.1 or 0.3; depth 3, 4 or 6; subsample 0.8 or 1.0 | 54 |
| SVM | C 0.1 to 100; linear or RBF kernel; gamma scale, 0.01 or 0.1 | 24 |

### Class weighting and threshold

About three in ten candidates were hired, so each model was tuned a second time with balanced class weights: a mistake on a hired candidate counts more during training. XGBoost has no class weight, so it got `scale_pos_weight` = 2.2209, the ratio of not-hired to hired candidates in the training rows. Logistic Regression had already tried both weightings in its own grid, so its balanced run fixes the weight and tries 10 settings.

A candidate normally counts as hired when the probability is at least 0.5. For the two best tuned models, every threshold from 0.05 to 0.95 was tried on the validation rows and the one with the best F1 was kept: 0.37 for Random Forest and 0.27 for XGBoost.

### Results on the validation rows

Best validation F1 first. CV F1 is the mean over the 5 folds of the training rows.

| Run | Best settings | Threshold | CV F1 | Val F1 | Val recall | Val precision | Val ROC-AUC |
|---|---|---|---|---|---|---|---|
| threshold-forest-tuned | 200 trees, depth 10, all features | 0.37 | 0.858 | **0.882** | 0.857 | 0.909 | 0.905 |
| threshold-xgboost-tuned | 400 trees, rate 0.1, depth 6, subsample 1.0 | 0.27 | 0.880 | 0.879 | 0.886 | 0.873 | 0.922 |
| tune-forest-default | 200 trees, depth 10, all features | 0.5 | 0.858 | 0.879 | 0.829 | 0.935 | 0.905 |
| tune-xgboost-default | 400 trees, rate 0.1, depth 6, subsample 1.0 | 0.5 | 0.880 | 0.857 | 0.814 | 0.905 | 0.922 |
| tune-tree-default | gini, depth 7, leaf 5 | 0.5 | 0.842 | 0.857 | 0.814 | 0.905 | 0.912 |
| tune-xgboost-balanced | 200 trees, rate 0.1, depth 6, subsample 0.8 | 0.5 | 0.882 | 0.844 | 0.814 | 0.877 | 0.915 |
| tune-tree-balanced | entropy, depth 7, leaf 1 | 0.5 | 0.832 | 0.842 | 0.800 | 0.889 | 0.864 |
| tune-svm-balanced | RBF, C 100, gamma 0.01 | 0.5 | 0.795 | 0.840 | 0.786 | 0.902 | 0.901 |
| tune-forest-balanced | 200 trees, depth none, all features | 0.5 | 0.843 | 0.833 | 0.786 | 0.887 | 0.907 |
| tune-svm-default | linear, C 10 | 0.5 | 0.809 | 0.818 | 0.771 | 0.871 | 0.917 |
| tune-logistic-default | C 1, L2 | 0.5 | 0.813 | 0.806 | 0.743 | 0.881 | 0.915 |
| tune-logistic-balanced | C 100, L1 | 0.5 | 0.778 | 0.800 | 0.829 | 0.773 | 0.914 |
| baseline-majority-default | always "not hired" | | | 0 | 0 | 0 | 0.5 |

Every tuned model beats the baseline by far. The tree-based models do best, which fits the data: recruitment strategy and education level have large step effects that trees capture directly. Balanced class weights did not help here: every balanced run has a lower validation F1 than its default run, except SVM. Lowering the threshold did help. For Random Forest it raised validation recall from 0.829 to 0.857 and F1 from 0.879 to 0.882, with the same trained model.

## 6. Evaluation

### Model selection

`selection.select_best` reads the 12 tuning and threshold runs back from MLflow. The highest validation F1 wins, and ROC-AUC breaks a tie. A simpler model within 0.01 of the best F1 is preferred (`simplerModelMargin`). From simplest to most complex the order is Logistic Regression, Decision Tree, SVM, Random Forest, XGBoost.

The run logged this reason: "threshold-forest-tuned has the highest validation F1 (0.882), with threshold 0.37." XGBoost with its own threshold came second at 0.879, within the margin. XGBoost is the more complex model, so the rule keeps Random Forest. No simpler model came within 0.01: the Decision Tree reached 0.857.

The chosen model is a Random Forest with 200 trees, a maximum depth of 10, all features considered at every split, and a threshold of 0.37. It was trained again on the training and validation rows together (1,275 rows) with these settings.

### The test score

The test rows were read once, by `selection.evaluate_on_test`, in the run `select-forest-final`, tagged `test_reuse=false`. No other run has test scores.

| Metric | Random Forest | Majority baseline |
|---|---|---|
| Accuracy | 0.911 | 0.693 |
| Precision | 0.866 | 0 |
| Recall | 0.841 | 0 |
| F1 | **0.853** | 0 |
| ROC-AUC | **0.936** | 0.5 |

| | Predicted not hired | Predicted hired |
|---|---|---|
| Actually not hired (156) | 147 | 9 |
| Actually hired (69) | 11 | 58 |

![Confusion matrix on the test rows](images/test-confusion-matrix.png) ![ROC curve on the test rows](images/test-roc-curve.png)

For a recruiter this means: of the 69 candidates who were hired, the model finds 58 (recall 0.84). Of the 67 it recommends, 58 were hired (precision 0.87). It misses 11 hired candidates and recommends 9 who were not hired. The test F1 (0.853) is a little below the validation F1 (0.882). This is the usual small drop on rows that played no part in any choice, and it shows the validation score was not just luck.

![Feature importance of the chosen model](images/test-feature-importance.png)

The model leans most on the Aggressive recruitment strategy, then on the skill, interview and personality scores and the years of experience. This matches what the data report showed. Gender has almost no importance and age little.

### The evaluation checks

The checks come from the evaluation in proposal 1.1. Checks 1 to 3 are computed and logged by the `select` run. Check 4 is the deployment test (section 7).

| Check | Measure | Result | Target | Met |
|---|---|---|---|---|
| 1 | Test F1 | 0.853 | at least 0.80 | Yes |
| 1 | Test ROC-AUC | 0.936 | at least 0.85 | Yes |
| 1 | Test F1 above the majority baseline | 0.853 against 0 | above the baseline | Yes |
| 2 | Validation F1 against the tuned Logistic Regression | 0.882 against 0.806 | at least as good | Yes |
| 3 | Largest recall gap between groups on the test rows | 0.208 (gender) | at most 0.10 | **No** |
| 4 | Deployment: identical answers, invalid input rejected, under 1 s | 14 of 14 identical, 6 of 6 rejected, slowest 159 ms | 100%, all, under 1 s | Yes, on the Docker image |

### Fairness

Recall is the share of hired candidates the model finds. The selection rate is the share of all candidates it recommends. Both were measured per gender and per age group on the test rows.

![Recall and selection rate per group](images/test-fairness.png)

| Group | Candidates | Hired | Recall | Selection rate |
|---|---|---|---|---|
| Female | 105 | 35 | 0.943 | 0.362 |
| Male | 120 | 34 | 0.735 | 0.242 |
| Age 20 to 29 | 79 | 25 | 0.880 | 0.329 |
| Age 30 to 39 | 65 | 16 | 0.938 | 0.262 |
| Age 40 to 50 | 81 | 28 | 0.750 | 0.296 |

| Gap | Recall | Selection rate |
|---|---|---|
| Gender | **0.208** | 0.120 |
| Age group | **0.188** | 0.068 |

The target in the proposal is a recall gap of at most 0.10. **It is not met.** The model finds 33 of the 35 hired women but only 25 of the 34 hired men. It also finds fewer of the hired candidates aged 40 to 50 (21 of 28) than in the two younger groups.

What the numbers mean, and what they do not:

- **The groups are small.** Each gender has about 35 hired candidates on the test rows, so one missed candidate moves that group's recall by about 3 points. The gap is the difference between 2 missed women and 9 missed men. On the validation rows, the same model with all features had a gender gap of exactly 0.100. So the size of the gap depends strongly on which 225 candidates are in the test rows. It is still the honest figure from the one test evaluation, and it is reported as it is.
- **The model barely uses gender.** Its feature importance for gender is close to zero. The gap comes from the other attributes of the hired men and women in these rows, such as their recruitment strategy and scores, not from the model using gender directly.
- **Removing gender and age helps a little.** The run `fairness-forest-no-gender-age` trains the same model on the training rows with and without these two features and compares them on the validation rows, so the test rows stay untouched:

| On the validation rows | With all features | Without gender and age |
|---|---|---|
| F1 | 0.882 | 0.868 |
| Recall | 0.857 | 0.843 |
| Gender recall gap | 0.100 | 0.075 |
| Age group recall gap | 0.147 | 0.147 |
| Gender selection rate gap | 0.042 | 0.024 |

Without gender and age the model loses a little F1 (0.014) and narrows the gender gap. The age group gap stays the same, so it comes from other attributes that go with age, such as years of experience. The registered model keeps all ten features, as the proposal specifies. The model without them is logged and kept as an alternative.

For a recruiter, the gap means the recommendation is less likely to flag a strong male candidate, or a strong candidate aged 40 to 50, than a strong female candidate or a younger one. This is one more reason the result is only a recommendation, with the final decision staying with a person. The next steps would be to measure the gap on more data, for example with cross-validation over all non-test rows, and to try a threshold per group or the model without gender and age as the deployed version.

### Explanation of a prediction

Every prediction comes with the three features that changed its probability most. `explain.top_features` sets each feature in turn to a typical value and measures how much the probability of being hired changes. The typical value is the median for a number and the most common option for a category, taken from the 1,275 rows the final model was trained on and saved in `model.json`.

The notebook explains the first validation candidate: aged 40, male, PhD, 13 years of experience, 3 previous companies, 10.6 km away, interview score 6, skill score 3, personality score 92, Conservative strategy. The model gives a probability of 0.081, below the threshold of 0.37, so the candidate is not recommended. This candidate was in fact not hired.

| Feature | Value | Effect on the probability |
|---|---|---|
| Skill score | 3 (typical 53) | lowers it by 0.305 |
| Personality score | 92 (typical 49) | raises it by 0.056 |
| Education level | PhD (typical Bachelor's type 2) | raises it by 0.018 |

A recruiter can read this directly: the very low skill score weighs most against the candidate. The high personality score and the PhD help, but not enough.

## 7. Deployment

### The API

The FastAPI service in `app/` loads `models/model.pkl` once at start-up. It never loads any other pickle, and it accepts no files.

| Endpoint | What it does |
|---|---|
| `GET /health` | `ok` with the model version, used by Docker's health check |
| `GET /model` | The model's metadata from `model.json` (version, run, threshold) and the feature definitions the form is built from |
| `POST /predict` | Takes the ten attributes and returns the recommendation, the probability, the threshold, the three features, the model version and the note |

The request and the response follow the JSON Schemas in `shared/schemas/`, and the contract tests fail if the Pydantic models drift from them. Every invalid value is rejected with status 422 and a message in words, such as "Interview score is too high. Enter a whole number from 0 to 100." An unknown field, such as a name, is rejected too.

### The page

The page is plain HTML with Tailwind CSS in black and white, with no framework and no build step. The form says what to enter above every field. Fixed values are dropdowns whose options are explained, and every value outside its limits is caught before the form is sent.

![The form](images/page-form.png)

After the form is sent, a separate page shows only the result. It shows the recommendation, the probability against the threshold, the three features and whether each raised or lowered the probability, the note that a person decides, the entered data and the model version.

![The result page](images/page-result.png) ![The result page on a phone](images/page-result-phone.png)

The pages served from the Docker image were checked at 360, 390, 768 and 1280 px wide, with no errors in the browser console.

### Docker

The `Dockerfile` starts from `python:3.11-slim` and installs the pinned runtime packages in `requirements.txt` (MLflow and the notebook tools are not needed to serve). It copies the app, the package, the shared files and the model, and runs uvicorn on port 7860 as a user without root rights, with a health check.

```bash
docker build -t rekrutin .
docker run --rm -p 7860:7860 rekrutin
```

### The deployment test

Evaluation check 4 sends 20 requests to the running service and compares the answers with the notebook model (`tests/deploy/test_deploy.py`, cases in `tests/deploy/cases.json`). The full results are in `docs/data/deployment-test.md`.

| Cases | Result on the Docker image |
|---|---|
| 12 candidates from the test rows | All identical to the notebook model, probability to 6 decimals; the model agrees with the actual decision on all 12 |
| 2 candidates at the lowest and highest value of every range | Identical |
| 6 invalid requests (missing field, above maximum, negative, wrong category, text for a number, extra field) | All rejected with status 422 and a message in words |
| Response time | 99 to 159 ms for a prediction, about 10 ms for a rejection |

Every answer reported model version 1 and the run id of `select-forest-final`.

The service is served from Docker and is not deployed to Hugging Face. The course accepts either and recommends Docker. On a free Hugging Face account a Docker Space needs paid hardware, and a static Space cannot run the Python model.

## 8. Conclusion and limitations

RekrutIn meets its quality targets. The chosen Random Forest reaches a test F1 of 0.853 and a ROC-AUC of 0.936, against 0 and 0.5 for the majority baseline. It is clearly better than the tuned Logistic Regression (validation F1 0.882 against 0.806). The service gives exactly the notebook model's answers in under a second. Every run behind the model is tracked in MLflow, from the data report to the registered version the service reports. The test rows were used exactly once.

Limitations:

- **The fairness target is not met.** The recall gap between women and men on the test rows is 0.208, and between age groups 0.188, against a target of 0.10. Both are reported and discussed in section 6.
- **The data is synthetic.** The model learned how the dataset was generated, with recruitment strategy as by far the strongest signal. It says nothing about real candidates and must not be used for real hiring decisions.
- **Unusual inputs.** For a candidate far outside the training data, such as every score at 0, a tree model follows the nearest training rows. Its probability and explanation there are not meaningful: the lowest-edge test candidate is still recommended (0.455).
- **One test evaluation on 225 rows.** The test score and the group gaps come from a small set of rows and would move with another split.
- **No public link.** The service runs from the Docker image on a computer, not on a public host such as a Hugging Face Space.

## Appendix: reproducing the results

```bash
uv sync
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5050 --workers 1
uv run jupyter lab notebooks/rekrutin.ipynb
uv run pytest
docker build -t rekrutin .
docker run --rm -p 7860:7860 rekrutin
uv run pytest tests/deploy
```

The final run of the notebook, with all its outputs, is `docs/report/rekrutin-final-run.html`. A full clean run takes about four minutes and makes the same 16 runs.
