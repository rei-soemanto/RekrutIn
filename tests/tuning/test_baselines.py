import pandas as pd
import pytest

from rekrutin.baselines import train_majority_baseline


def test_the_majority_baseline_never_finds_a_hired_candidate(
    parts: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
) -> None:
    X_train, y_train, X_val, _ = parts

    baseline = train_majority_baseline(X_train, y_train, n_jobs=1)

    assert baseline.cv_metrics["f1"] == 0
    assert baseline.cv_metrics["accuracy"] == pytest.approx(1 - y_train.mean(), abs=0.01)
    assert set(baseline.pipeline.predict(X_val)) == {0}
