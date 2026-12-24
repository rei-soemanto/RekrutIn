# Architecture

RekrutIn has three parts that meet at the files in `shared/`:

1. **The notebook** (`notebooks/rekrutin.ipynb`) trains and compares the models. It only calls functions from `src/rekrutin`, and every training run is logged to MLflow.
2. **The package** (`src/rekrutin`) holds all the logic: data, preprocessing, tuning, evaluation, fairness, explanation and export.
3. **The app** (`app`) loads the exported model once at start-up and serves the API and the page.

## From data to prediction

1. The dataset is checked against `shared/features.json` and split once into training, validation and test rows.
2. Each model is a scikit-learn Pipeline, so its preprocessing is fitted on training rows only.
3. The models are tuned with cross-validation on the training rows, then compared on the validation rows.
4. The selected model is retrained on the training and validation rows and evaluated once on the test rows.
5. It is registered in MLflow and exported as `models/model.pkl`, with its metadata in `models/model.json`.
6. The app validates a request, runs the pipeline, applies the threshold, explains the result and returns it.

## Shared files

| File | What it holds |
|---|---|
| `shared/features.json` | The ten features in pipeline column order, and the target |
| `shared/config.json` | Seed, split ratios, folds, parameter grids, threshold, MLflow names, fairness gap, age groups |
| `data/splits/split.json` | The fixed training, validation and test rows |
| `shared/schemas/prediction-request.schema.json` | What `POST /predict` accepts |
| `shared/schemas/prediction-response.schema.json` | What `POST /predict` returns |

`src/rekrutin/config.py` reads the first two with `load_config()` and `load_features()`. The tests in `tests/contract` fail when the features and the schemas stop matching.

### Features

- `name` is the dataset column and `key` is the field name in the API.
- A numeric feature has `min`, `max`, `unit` and `step`. A binary or category feature has `categories`.
- `hint` is the instruction shown above the field. A category can have a `description`, shown after its label in the dropdown.
- `labelsConfirmed` is `true` once the meaning of the codes has been checked on the Kaggle data card.
- `step` only guides the form. The API accepts any number inside the range for a `float` feature.

### Settings

- `ageGroups` lists the edges of the groups. The lower edge is included and the upper edge is not, so `[20, 30, 40, 51]` means 20 to 29, 30 to 39 and 40 to 50.
- `grids` has one entry per model: `logistic`, `tree`, `forest`, `xgboost` and `svm`. These names are also used in the MLflow run names, which are explained in [mlflow.md](mlflow.md).

### Models and runs

- A probability equal to the threshold counts as hired, on the page and in the metrics.
- `tune` searches the grid with GridSearchCV, scores every candidate with accuracy, precision, recall, F1 and ROC-AUC, and keeps the one with the best mean F1. The cross-validation folds are shuffled with the fixed seed, so a search gives the same result every time.
- With `class_weight="balanced"`, the class weight is fixed instead of searched. XGBoost has no class weight, so it gets `scale_pos_weight`: the number of not-hired candidates divided by the number of hired ones in the training rows.
- `threshold_for` tries every threshold from 0.05 to 0.95 in steps of 0.01 and keeps the one with the best F1. If several tie, it keeps the one nearest the default threshold.
- The feature importance chart shows the trees' own importances, the size of the coefficients for a linear model, and the drop in ROC-AUC when a feature is shuffled for an SVM with an RBF kernel. The majority baseline has no chart.

### Selection, fairness and explanation

- `select_best` reads the tuning and threshold runs back from MLflow. The highest validation F1 wins and ROC-AUC breaks a tie. A simpler model within `simplerModelMargin` of the best F1 is preferred, from simplest: Logistic Regression, Decision Tree, SVM, Random Forest, XGBoost.
- `retrain` builds the chosen model again from its logged settings and fits it on the training and validation rows together.
- `evaluate_on_test` is the only function that reads the test rows. It scores the chosen model and the references passed to it, groups the predictions by gender and age group, and tags the run `test_reuse=true` if any earlier run already has test scores.
- `evaluation_checks` compares the results with the targets in `shared/config.json`: check 1 (test F1 and ROC-AUC, and the majority baseline), check 2 (validation F1 against `tune-logistic-default`) and check 3 (the largest recall gap against `fairnessGap`). Check 4 is the deployment test in `tests/deploy`.
- The run without gender and age trains the chosen model on the training rows with and without those two features and compares them on the validation rows, so the test rows stay untouched.
- `top_features` sets each feature in turn to its reference value (the median of a number, rounded for whole numbers, or the most common category, from the rows the final model was trained on) and measures how much the probability of being hired changes. The reference values are saved in `models/model.json`.

### Top features in the response

`topFeatures` always has three entries, largest effect first. `effect` is the size of the change in probability, between 0 and 1. `direction` is `raises`, `lowers`, or `none` when the feature made no difference for this candidate.

### The split

`data/splits/split.json` was made once and never changes, so every run uses the same rows. It stores the row numbers of each part, counted from 0 in the order of the CSV file, with the seed, the ratios, the share hired in each part and the hash of the dataset. `save_split` refuses to overwrite it, and `load_split` stops if the dataset file has changed since the split was made.

## Functions between the modules

These signatures are the agreement between the modules. Capitalised return types such as `Split` are small typed classes defined in the module that returns them.

### `data.py`

```python
load_raw(path: Path = RAW_PATH) -> DataFrame
validate(df: DataFrame) -> ValidationReport
file_hash(path: Path = RAW_PATH) -> str
make_split(df: DataFrame, seed: int, data_hash: str) -> Split
save_split(split: Split, path: Path = SPLIT_PATH) -> None
load_split(path: Path = SPLIT_PATH, data_path: Path = RAW_PATH) -> Split
X_y(df: DataFrame, rows: list[int]) -> tuple[DataFrame, Series]
```

### `eda.py`

```python
class_balance(df: DataFrame) -> DataFrame
feature_summary(df: DataFrame) -> DataFrame
category_summary(df: DataFrame) -> DataFrame
data_report(df: DataFrame, folder: Path) -> list[Path]
```

### `tracking.py`

```python
connect(tracking_uri: str | None = None) -> None
start_run(stage: str, model: str, variant: str, owner: str) -> ActiveRun
log_params(params: dict[str, object]) -> None
log_metrics(metrics: dict[str, float], prefix: str) -> None
log_figures(figures: dict[str, Figure]) -> None
log_files(paths: list[Path], folder: str) -> None
log_evaluation(evaluation: Evaluation, prefix: str) -> None
log_model(pipeline: Pipeline, X_example: DataFrame) -> None
register(run_id: str) -> str
```

### `features.py` and `baselines.py`

```python
build_preprocessor(features: list[Feature] | None = None, drop: tuple[str, ...] = ()) -> ColumnTransformer
build_pipeline(estimator: BaseEstimator, drop: tuple[str, ...] = ()) -> Pipeline
majority_baseline() -> Pipeline
train_majority_baseline(X: DataFrame, y: Series) -> TrainedModel
```

### `tuning.py`

```python
make_estimator(name: str, class_weight: str | None = None, y: Series | None = None) -> BaseEstimator
param_grid(name: str, class_weight: str | None = None) -> dict[str, list]
tune(name: str, X: DataFrame, y: Series, class_weight: str | None = None) -> TrainedModel
cross_validated(name: str, variant: str, pipeline: Pipeline, X: DataFrame, y: Series) -> TrainedModel
threshold_for(y_true: Series, y_prob: ndarray) -> float
best_threshold(pipeline: Pipeline, X_val: DataFrame, y_val: Series) -> float
log_run(model: TrainedModel, X_train: DataFrame, X_val: DataFrame, y_val: Series, threshold: float | None = None) -> RunResult
log_threshold_run(result: RunResult, X_train: DataFrame, X_val: DataFrame, y_val: Series) -> RunResult
top_models(results: list[RunResult], count: int = 2) -> list[RunResult]
comparison(results: list[RunResult]) -> DataFrame
```

### `metrics.py`

```python
predict_labels(y_prob: ndarray, threshold: float) -> ndarray
classification_metrics(y_true: Series, y_prob: ndarray, threshold: float) -> dict[str, float]
classification_report_text(y_true: Series, y_prob: ndarray, threshold: float) -> str
confusion_matrix_figure(y_true: Series, y_prob: ndarray, threshold: float) -> Figure
roc_curve_figure(y_true: Series, y_prob: ndarray) -> Figure
feature_importance(pipeline: Pipeline, X: DataFrame, y: Series) -> Series
feature_importance_figure(importance: Series) -> Figure
evaluate(pipeline: Pipeline, X: DataFrame, y: Series, threshold: float) -> Evaluation
```

### `selection.py` and `fairness.py`

```python
candidate_runs(run_ids: list[str] | None = None) -> DataFrame
select_best(runs: DataFrame) -> Candidate
retrain(candidate: Candidate, X: DataFrame, y: Series, drop: tuple[str, ...] = ()) -> Pipeline
log_selection(candidate: Candidate, runs: DataFrame) -> None
evaluate_on_test(pipeline: Pipeline, X_test: DataFrame, y_test: Series, threshold: float, references: dict[str, tuple[Pipeline, float]] | None = None) -> FinalEvaluation
evaluation_checks(result: FinalEvaluation, candidate: Candidate, runs: DataFrame) -> DataFrame
log_checks(checks: DataFrame) -> None
age_groups(ages: Series) -> Series
gender_groups(genders: Series) -> Series
group_metrics(y_true: Series, y_pred: ndarray, groups: Series) -> DataFrame
fairness_report(pipeline: Pipeline, X: DataFrame, y: Series, threshold: float) -> FairnessReport
log_fairness(report: FairnessReport, prefix: str) -> None
compare_without_sensitive(all_features: Pipeline, without: Pipeline, X_val: DataFrame, y_val: Series, threshold: float, base_run: str) -> DataFrame
```

### `explain.py` and `export.py`

```python
reference_values(X_train: DataFrame) -> dict[str, float]
top_features(pipeline: Pipeline, row: DataFrame, reference: dict[str, float], k: int) -> list[FeatureEffect]
export(run_id: str, reference: dict[str, float], X_check: DataFrame, folder: Path = MODELS_DIR) -> tuple[Path, Path]
read_info(folder: Path = MODELS_DIR) -> ModelInfo
```

`explain.py` and `config.py` import neither MLflow nor matplotlib, so the app and the Docker image only need the packages in `requirements.txt`.

## API

| Endpoint | Returns |
|---|---|
| `GET /health` | Whether the service is ready |
| `GET /model` | `models/model.json` with the feature definitions, used to build the form |
| `POST /predict` | The recommendation, as described in the response schema |

- The app loads `models/model.pkl` and `models/model.json` once at start-up. It refuses to start if the installed scikit-learn or XGBoost version differs from the one in `model.json`, or if the model's features differ from `shared/features.json`. It never loads any other pickle file.
- The request model is built from `shared/features.json`, so the API accepts exactly the same ranges and options as the form. Whole numbers must be sent as whole numbers, and text is never turned into a number.
- An invalid request gets status 422 with `detail` (one sentence) and `errors` (one entry per problem with `field` and `message`). The messages are in words, for example "Age is too high. Enter a whole number from 20 to 50 years."
- The service keeps nothing it receives: no log of candidates, no database.

## Container

`requirements.txt` holds only what the service needs, exported from `uv.lock`; the training packages (MLflow, matplotlib) are in the `train` group and stay out of the image:

```bash
uv export --no-default-groups --no-hashes --no-emit-project --format requirements-txt -o requirements.txt
```

XGBoost asks for `nvidia-nccl-cu12` on Linux, a 337 MB library for training on several GPUs. RekrutIn runs on the CPU, so `exclude-dependencies` in `pyproject.toml` leaves it out. The `Dockerfile` installs with `--no-deps`, because pip would otherwise add it back; `requirements.txt` already lists every package the service needs.

The `Dockerfile` starts from `python:3.11-slim`, copies `app`, `src/rekrutin`, `shared` and the two model files, runs as a user without root rights (uid 1000) and starts uvicorn on port 7860.
