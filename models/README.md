# Exported model

| File | What it holds |
|---|---|
| `model.pkl` | The selected scikit-learn Pipeline, preprocessing and classifier together, saved with `pickle` |
| `model.json` | Its registered version, the MLflow run it came from, the algorithm, the threshold, the features in column order, the reference values for the explanation, and the scikit-learn and XGBoost versions it was saved with |

Both files are written only by `rekrutin.export.export`, from section 5 of the notebook. It registers the model of the `select` run in the MLflow Model Registry as `RekrutIn`, loads that registered version, saves it here, and checks that the saved file gives exactly the same probabilities as the registered version on the validation rows.

Never edit or replace these files by hand. A pickle file runs code when it is loaded, so the app loads only `models/model.pkl` built this way and baked into the Docker image, never a file sent by a user or downloaded while it runs. The app refuses to start if the installed scikit-learn or XGBoost version differs from the one in `model.json`.

To find the run behind the model, open the version in `model.json` under **Model registry**, **RekrutIn** in the MLflow web interface, or search for its `runId`.
