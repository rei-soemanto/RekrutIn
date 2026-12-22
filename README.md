# RekrutIn

A hiring-decision recommender with a full MLOps workflow. Enter a candidate's ten recruitment attributes in a simple web page and RekrutIn recommends hired or not hired, shows the probability against the decision threshold, and lists the three features that mattered most. Every model behind it was trained and compared in one MLflow notebook, tracked in MLflow, exported as a pickle file and served from a Docker container.

Built for the Machine Learning course at Universitas Ciputra Surabaya. Supports SDG 8 (decent work) and SDG 10 (reduced inequalities). The model is trained on synthetic data and is a decision aid only: a person always makes the final decision.

## How it works

| Step | Technique |
|---|---|
| Prepare the data | Validation against the feature definitions, one stratified 70/15/15 split with a fixed seed |
| Preprocess | scikit-learn Pipeline: StandardScaler for numbers, one-hot encoding for categories |
| Train and compare | Logistic Regression, Decision Tree, Random Forest, XGBoost and SVM, tuned with GridSearchCV and stratified 5-fold cross-validation, against a majority-class baseline |
| Handle uneven classes | Class weighting and a decision threshold tuned on the validation set |
| Track everything | MLflow: parameters, metrics, charts and the model of every run; the Model Registry for versions |
| Choose and check | Best validation F1, one evaluation on the test set, recall and selection rate per gender and age group |
| Serve | The selected pipeline as a pickle file behind a FastAPI endpoint and a plain HTML frontend, in Docker |

## Repository layout

| Path | What |
|---|---|
| `notebooks/rekrutin.ipynb` | The MLflow notebook: data, preprocessing, tuning, selection, fairness, export |
| `src/rekrutin` | The Python package the notebook and the app use |
| `app` | FastAPI service and the HTML pages |
| `data` | The dataset and the fixed split |
| `models` | The exported model and its metadata |
| `shared` | Settings, feature definitions and the API contract |
| `tests` | pytest suites |
| `docs` | Architecture, data report, evaluation results, report material |

## Prerequisites

- [uv](https://docs.astral.sh/uv/) (it installs Python 3.11 itself)
- Docker, to build and run the container

## Setup and run

```bash
uv sync
uv run nbstripout --install                                            # once per clone, clears notebook outputs on commit
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5050 --workers 1  # http://127.0.0.1:5050
uv run jupyter lab notebooks/rekrutin.ipynb                            # run the experiments
uv run uvicorn app.main:app --reload --port 8000                       # http://localhost:8000

docker build -t rekrutin .
docker run --rm -p 7860:7860 rekrutin                                  # http://localhost:7860
uv run pytest tests/deploy                                             # the 20 deployment cases, against the running service
```

`requirements.txt` lists only what the service needs. After a change to the packages, export it again:

```bash
uv export --no-default-groups --no-hashes --no-emit-project --format requirements-txt -o requirements.txt
```

## Run it on Hugging Face

The same image runs as a Hugging Face Docker Space. Create a Space with the Docker SDK and a blank template, log in with `uvx --from huggingface_hub hf auth login`, then upload the files the image needs and the Space README:

```bash
uvx --from huggingface_hub hf upload <account>/<space> . . --repo-type space \
  --include "Dockerfile" --include ".dockerignore" --include "requirements.txt" \
  --include "app/**" --include "src/rekrutin/**" --include "shared/**" --include "models/model.*" \
  --exclude "**/__pycache__/**"
uvx --from huggingface_hub hf upload <account>/<space> docs/space/README.md README.md --repo-type space
```

Upload again after every new export of the model; the Space rebuilds itself.

## Dataset

Predicting Hiring Decisions in Recruitment Data by Rabie El Kharoua, published on Kaggle under CC BY 4.0. 1,500 synthetic candidate records with 10 features and a binary hiring decision.

## Never commit

The MLflow store (`mlflow.db`, `mlartifacts/`, `mlruns/`), notebook outputs and `.env` files.

## Features

| Feature | Status |
|---|---|
| Repository and CI | Done |
| Feature definitions and API contract | Done |
| Data validation and exploration | In progress |
| Stratified split | Done |
| MLflow tracking | Done |
| Preprocessing pipeline | Done |
| Baseline models | Done |
| Model tuning | Done |
| Class weighting and threshold | Done |
| Evaluation metrics and charts | Done |
| Model selection and test evaluation | Done |
| Fairness check | Done |
| Prediction explanation | Done |
| Pickle export and model registry | Done |
| Prediction API | Done |
| Page design | Done |
| Web page | Done |
| Docker image and Hugging Face Space | In progress |
| Deployment test cases | Done |
| Deployment tests | In progress |
| Final experiment run | Done |
| Final checks | Done |
| Final report | Done |
| Demo and test guide | Done |

## Progress so far

- The project installs with one command, and every pull request is checked for linting, formatting, tests and leftover notebook outputs.
- The ten candidate features, the experiment settings and the format of a prediction are each defined in one place, and the tests fail if they stop matching.
- The dataset is in the repository with its source and licence, and one function checks it against the feature definitions and lists every problem it finds without changing the data.
- A data report can be generated with the class balance, the share of candidates hired for each feature and the correlations.
- The data is split once into 1,050 training, 225 validation and 225 test rows with the same share of hired candidates in each, and every run loads that same split.
- The notebook connects to MLflow, checks and explores the data, and logs the data report as the first tracked run. [A guide](docs/mlflow.md) explains how to find, read and compare runs.
- [The page design](docs/design/README.md) has a working prototype: a black and white form that says what to enter above every field, offers explained options, and catches every value outside the allowed limits, and a separate page that shows only the result.
- Every model prepares its input inside one pipeline that is fitted on training rows only and can be saved and loaded again without changing a prediction.
- Every run is scored with accuracy, precision, recall, F1 and ROC-AUC, with a confusion matrix, a ROC curve, a feature importance chart and a classification report.
- The notebook trains a majority-class baseline and tunes all five models with grid search and 5-fold cross-validation, once as they are and once with balanced class weights, then picks a better decision threshold for the two best models. Every one of these is a run in MLflow, and a table compares them all.
- The notebook chooses the best model from the logged runs, trains it again on the training and validation rows, and evaluates it once on the test rows next to the majority baseline, with every evaluation check and its result logged in the same run.
- Recall and selection rate are reported per gender and per age group, with every gap shown even when it is above the target, and the chosen model is trained once more without gender and age to compare.
- Every prediction explains itself with the three features that changed the probability most, and whether each one raised or lowered it.
- The chosen model is registered in MLflow and exported as a pickle file with its metadata, checked to give exactly the same probabilities as the registered version.
- The API answers with the recommendation, the probability, the threshold, the three reasons, the model version and the note that a person decides, and it rejects every value outside the allowed limits with a message in words.
- The form and the result page now use the real model through the API.
- The service runs in a Docker image as a user without root rights, and 20 deployment cases check it against the notebook model, including six invalid requests.
- The whole notebook was run once more from an empty MLflow store, which gives one complete set of 16 runs. A summary table at the end lists every run in order, and the run with all its outputs is saved in [the report folder](docs/report/rekrutin-final-run.html).
- The Docker image passes all 20 deployment cases, with answers identical to the notebook model, every invalid request rejected and every answer in under a second. [The results](docs/data/deployment-test.md) are written up; the Hugging Face Space still has to be tested.
- A fresh clone was checked end to end, and every product rule was checked against the code and the runs. [The checklist](docs/report/final-qa.md) also lists what is still open.
- [The final report](docs/report/report.md) covers the data, the tracked workflow, the models, the test evaluation, the fairness results with the gap that is above its target, and the deployment.
- [A demo and test guide](docs/report/study-guide.md) shows how to run the demo, follow the deployed model back to its run, and answer questions about every run.

## Contributors

| Name | What they built |
|---|---|
| Rei Putra Soemanto | The project setup, the test setup with a generated sample, the automatic checks on every pull request, the feature definitions, settings and prediction format that the notebook and the app share, the dataset checks, the generated data report with its charts, the fixed training, validation and test split, the MLflow tracking with the notebook's setup and data sections and a guide to reading the runs, the page design with a working prototype of the form and the result page, the preprocessing pipeline, the evaluation metrics and charts, the majority-class baseline, the tuning of the five models with class weighting and threshold runs in the notebook, the model selection with the single test evaluation, the fairness check with the run without gender and age, the explanation of each prediction, the pickle export with the model registry, the prediction API, the form and result pages connected to it, the Docker image, the 20 deployment test cases, the final run of the whole notebook with a summary of every run, the deployment test results, the final checks, the final report, and the demo and test guide |
