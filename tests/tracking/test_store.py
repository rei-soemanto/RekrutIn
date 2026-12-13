from pathlib import Path

import mlflow


def test_runs_are_stored_in_the_temporary_database(tracking_uri: str, tmp_path: Path) -> None:
    experiment_id = mlflow.create_experiment(
        "store-check", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    with mlflow.start_run(experiment_id=experiment_id) as run:
        mlflow.log_metric("f1", 0.5)

    assert mlflow.get_tracking_uri() == tracking_uri
    assert mlflow.get_run(run.info.run_id).data.metrics["f1"] == 0.5
    assert (tmp_path / "mlflow.db").exists()
