# Final QA

The checks made before the code freeze, on a fresh clone of the repository, with the final experiment run in the official MLflow store.

## Fresh clone

| Check | Result |
|---|---|
| `git clone`, then `uv sync --frozen` | Installs with no changes to `uv.lock` |
| `ruff check`, `ruff format --check` | Clean |
| `nbstripout --verify notebooks/rekrutin.ipynb` | The committed notebook has no outputs |
| `uv run pytest` with no service running | 148 passed, 20 skipped (the deployment cases skip when nothing answers) |
| `docker build` and `docker run` from the clone | Builds; the health check answers `ok` with model version 1 |
| `uv run pytest tests/deploy` against that container | 22 passed |
| Local-only files | None of the team's local planning files are in the clone |

## Final experiment run

| Check | Result |
|---|---|
| The notebook runs top to bottom against an empty `mlflow.db` | Yes, in about 4 minutes, with no errors |
| Every run has its name and the tags `stage`, `model`, `variant`, `owner`, `data_version`, `split_seed` | All 16 runs |
| Every run that trains a model logs its parameters, metrics, charts and model | All 15; the data report run trains nothing and logs the data report instead |
| Only one run has test scores | `select-forest-final`, tagged `test_reuse=false` |
| The registered version matches `models/model.json` | Version 1, from run `select-forest-final`, with the same run id |
| `models/model.pkl` matches the registered model | The export checks that both give exactly the same probabilities; the file is byte for byte the same as the one exported in the earlier development run |
| Section 6 shows the summary table | Yes, 16 runs |
| The run is saved with its outputs | `docs/report/rekrutin-final-run.html` |
| The store is backed up | `mlflow.db` and `mlartifacts/` zipped for the team drive, never committed |

## Product rules

| Rule | Checked by | Result |
|---|---|---|
| PR-01 A recommendation, not a decision | The note on the result page and in every API answer; no endpoint ranks, filters or rejects candidates | Holds |
| PR-02 Every prediction explains itself | Every answer has the class, probability, threshold, three features and model version; the response schema requires all of them | Holds |
| PR-03 Every training run is tracked | Every model in the notebook is trained inside `tracking.start_run`. One cell in section 3 fits the preprocessing alone, outside a run, only to list the 15 column names; it trains no model and nothing from it is reported | Holds |
| PR-04 One fixed split | `data.load_split` refuses a split made from another version of the data; every run carries the same `data_version` and `split_seed` | Holds |
| PR-05 No leakage | Preprocessing is fitted inside the pipeline; settings come from cross-validation and the threshold from the validation rows | Holds |
| PR-06 The test set is used once | Only `selection.evaluate_on_test` reads the test rows; one run has test scores and `test_reuse=false` | Holds |
| PR-07 Fairness is always reported | Recall and selection rate per gender and age group are logged; the recall gap of 0.208 is above the target of 0.10 and is shown as "not met" in the checks, the notebook and the report | Holds; the target itself is not met |
| PR-08 Only our own pickle is loaded | The app unpickles only `models/model.pkl` from its own folder, refuses other library versions, and accepts no files | Holds |
| PR-09 Same ranges everywhere | `data.validate`, the Pydantic request model and the form all read `shared/features.json`; the contract tests compare the schemas; invalid values get messages in words | Holds |
| PR-10 No personal identifiers | No name, email or ID field; an extra field such as `name` is rejected; the service keeps nothing it receives | Holds |

## README

| Check | Result |
|---|---|
| Features table | True: every finished feature is Done; the data report findings and the Hugging Face Space are In progress |
| Progress so far | Every line describes something that is merged or in this branch |
| Contributors | Lists only finished work |

## Fixed during QA

- On a new `mlflow.db`, the MLflow server with its default four workers could time out on the first run. The documented command now starts it with `--workers 1`.

## Still open

- The Hugging Face Space is created but empty, with the Gradio SDK; the files still have to be uploaded, and the deployment cases run against it.
- The written data report findings are not in the repository yet.
- The recall gap between men and women on the test rows (0.208) is above the target. It is discussed in the evaluation section of the report.
