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
log_model(pipeline: Pipeline, X_example: DataFrame) -> None
register(run_id: str) -> str
```

### `features.py` and `baselines.py`

```python
build_preprocessor(features: list[Feature], drop: tuple[str, ...] = ()) -> ColumnTransformer
build_pipeline(estimator: BaseEstimator, drop: tuple[str, ...] = ()) -> Pipeline
majority_baseline() -> Pipeline
default_logistic() -> Pipeline
```

### `tuning.py`

```python
param_grid(model_name: str) -> dict[str, list]
tune(model_name: str, X: DataFrame, y: Series, class_weight: str | None = None) -> SearchResult
best_threshold(pipeline: Pipeline, X_val: DataFrame, y_val: Series) -> float
```

### `metrics.py`

```python
classification_metrics(y_true: Series, y_prob: ndarray, threshold: float) -> dict[str, float]
classification_report_text(y_true: Series, y_prob: ndarray, threshold: float) -> str
confusion_matrix_figure(y_true: Series, y_prob: ndarray, threshold: float) -> Figure
roc_curve_figure(y_true: Series, y_prob: ndarray) -> Figure
feature_importance_figure(pipeline: Pipeline, features: list[Feature]) -> Figure
```

### `selection.py` and `fairness.py`

```python
select_best(runs: DataFrame) -> Candidate
retrain(candidate: Candidate, X: DataFrame, y: Series) -> Pipeline
evaluate_on_test(pipeline: Pipeline, X_test: DataFrame, y_test: Series, threshold: float) -> dict[str, float]
age_groups(ages: Series) -> Series
group_metrics(y_true: Series, y_pred: ndarray, groups: Series) -> DataFrame
fairness_report(pipeline: Pipeline, X_test: DataFrame, y_test: Series, threshold: float) -> FairnessReport
```

### `explain.py` and `export.py`

```python
reference_values(X_train: DataFrame) -> dict[str, float]
top_features(pipeline: Pipeline, row: DataFrame, reference: dict[str, float], k: int) -> list[FeatureEffect]
export(version: str) -> tuple[Path, Path]
```

## API

| Endpoint | Returns |
|---|---|
| `GET /health` | Whether the service is ready |
| `GET /model` | `models/model.json` with the feature definitions, used to build the form |
| `POST /predict` | The recommendation, as described in the response schema |
