# Using MLflow

Every model in this project is trained inside an MLflow run. A run is the record of one training: what was trained, with which settings and data, and how well it did. This guide shows how to start MLflow and how to find, read and compare the runs.

## Start it

From the repository root, start the server and leave the terminal open:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5050 --workers 1
```

Then open http://127.0.0.1:5050. The runs are stored in `mlflow.db` and the charts and models in `mlartifacts/`. Both stay on your computer and are never committed, so you only see the runs that were made on that computer.

In a second terminal, open the notebook and run it from the top:

```bash
uv run jupyter lab notebooks/rekrutin.ipynb
```

If a cell says "No MLflow server", the server is not running. `--workers 1` keeps the server to one process: with several, the first run on a new `mlflow.db` can time out while they all set up the store at once.

## How runs are named

Every run is called `<stage>-<model>-<variant>`. For example, `tune-xgboost-balanced` is the tuning of XGBoost with balanced class weights.

| Stage | What happens in the run |
|---|---|
| `data-report` | The dataset is checked and summarised; no model is trained |
| `baseline` | A simple model to compare the others with |
| `tune` | The best settings for one model are searched with cross-validation |
| `threshold` | The cut-off between hired and not hired is chosen on the validation rows |
| `select` | The chosen model is trained again and evaluated once on the test rows |
| `fairness` | The chosen model is trained without gender and age, to compare |

Each run also has these tags:

| Tag | Meaning |
|---|---|
| `stage`, `model`, `variant` | The three parts of the name |
| `owner` | Who made the run |
| `data_version` | The first 12 characters of the dataset's hash; the same value means the same data |
| `split_seed` | The seed of the fixed split |
| `test_reuse` | Only on runs that read the test rows: `false` for the first, `true` for any later one |

## Find a run

1. At the top left, switch from **GenAI** to **Model training**. The menus for models are hidden until you do.
2. Open **Experiments**, then **rekrutin-hiring**. The **Runs** page lists every run, newest first.
3. Click **Columns** to show metrics such as `val_f1`, and **Sort** to put the best run first.
4. To filter, type in the search box:

| To find | Type |
|---|---|
| All tuning runs | `tags.stage = 'tune'` |
| All XGBoost runs | `tags.model = 'xgboost'` |
| Runs with a validation F1 above 0.8 | `metrics.val_f1 > 0.8` |
| Both conditions | `tags.stage = 'tune' and metrics.val_f1 > 0.8` |

## Read a run

Click the name of a run. The **Overview** tab shows:

- **Tags**: what kind of run it is, and which data and split it used.
- **Metrics**: the scores. The start of the name says which rows were scored.
- **Parameters**: the settings the model was trained with.
- **Logged models**: the trained model, including its preprocessing.
- **Registered models**: the version number, if this model was registered.

The **Artifacts** tab has the charts in `charts/` (confusion matrix, ROC curve and feature importance), the classification report in `reports/`, and the model in `model/`.

The parameters include the model's best settings from the grid search, the threshold, the class weight, the features used, the seed and the number of settings tried (`candidates`). A threshold run also names the run it started from in `base_run`.

The `select` run names the run it chose in `selected_run` and says why in `reason`. Its artifacts add `selection/` (the table of candidates, the reason and the evaluation checks) and `fairness/` (recall and selection rate per gender and per age group). Its model is the one that was registered and exported. The `fairness` run names the chosen run in `base_run` and lists the features it left out in `dropped`.

| Metric starts with | Scored on |
|---|---|
| `cv_` | Cross-validation inside the training rows |
| `val_` | The validation rows, used to compare models |
| `val_default_` | The validation rows at the default threshold of 0.5, in a threshold run |
| `test_` | The test rows, used once for the chosen model |
| `test_baseline_` | The test rows, scored by the majority baseline next to the chosen model |
| `test_fairness_` | Recall, selection rate and the largest gaps per gender and age group on the test rows |
| `selected_val_` | The validation scores of the chosen run, copied into the `select` run |
| `val_all_features_` | The validation rows, scored by the model with all features, in the `fairness` run |
| `data_` | Facts about the dataset, not a score |

## Compare runs

On the **Runs** page, tick two or more runs and click **Compare**. The page puts their parameters and metrics side by side. The chart button next to the search box draws the metrics of all listed runs.

## Follow the deployed model back to its run

1. Open **Model registry**, then **RekrutIn**.
2. Open the version that the app shows.
3. Follow its link to the source run to see the data, the settings and the scores behind it.

## Questions to practise

Open a run and answer these from what you see:

1. What was trained, and with which settings?
2. Which data and split did it use? Where can you see that?
3. What are its validation F1 and recall, and what do they mean for a recruiter?
4. Which run is better than this one, and what is different about it?
5. Why do we compare F1 and not only accuracy?
6. Why do most runs have no `test_` metrics?

The last two have short answers. About 69% of the candidates were not hired, so a model that always says "not hired" is 69% accurate and still useless. And the test rows only give an honest score if they are used once, after the model is chosen.
