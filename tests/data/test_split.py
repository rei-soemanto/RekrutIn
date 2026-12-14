from pathlib import Path

import pandas as pd
import pytest

from rekrutin.config import load_config, load_features
from rekrutin.data import X_y, file_hash, load_raw, load_split, make_split, save_split


def test_saved_split_covers_every_row_once() -> None:
    split = load_split()

    assert [len(split.train), len(split.validation), len(split.test)] == [1050, 225, 225]
    assert sorted([*split.train, *split.validation, *split.test]) == list(range(1500))


def test_saved_split_uses_the_configured_seed_and_ratios() -> None:
    split = load_split()

    assert split.seed == load_config().seed
    assert split.ratios == load_config().split


def test_every_part_keeps_the_class_ratio_within_one_point() -> None:
    df = load_raw()
    split = load_split()
    overall = df["HiringDecision"].mean()

    for name in ("train", "validation", "test"):
        share = df["HiringDecision"].iloc[getattr(split, name)].mean()
        assert share == pytest.approx(overall, abs=0.01)
        assert split.hired_share[name] == pytest.approx(share, abs=0.0001)


def test_the_saved_split_can_be_made_again() -> None:
    assert make_split(load_raw(), load_config().seed, file_hash()) == load_split()


def test_another_seed_gives_another_split(sample_frame: pd.DataFrame) -> None:
    first = make_split(sample_frame, 1, "hash")

    assert first == make_split(sample_frame, 1, "hash")
    assert first.test != make_split(sample_frame, 2, "hash").test


def test_a_saved_split_is_never_overwritten(sample_frame: pd.DataFrame, tmp_path: Path) -> None:
    path = tmp_path / "split.json"
    save_split(make_split(sample_frame, 1, "hash"), path)
    before = path.read_bytes()

    with pytest.raises(FileExistsError):
        save_split(make_split(sample_frame, 2, "hash"), path)

    assert path.read_bytes() == before


def test_a_split_from_other_data_is_rejected(sample_frame: pd.DataFrame, tmp_path: Path) -> None:
    data_path, split_path = tmp_path / "data.csv", tmp_path / "split.json"
    sample_frame.to_csv(data_path, index=False)
    split = make_split(sample_frame, 1, file_hash(data_path))
    save_split(split, split_path)
    assert load_split(split_path, data_path) == split

    sample_frame.iloc[1:].to_csv(data_path, index=False)

    with pytest.raises(ValueError, match="different version of data.csv"):
        load_split(split_path, data_path)


def test_x_y_separates_the_features_from_the_target(sample_frame: pd.DataFrame) -> None:
    X, y = X_y(sample_frame, [3, 5, 8])

    assert list(X.columns) == load_features().names
    assert X.index.tolist() == [3, 5, 8]
    assert y.tolist() == sample_frame["HiringDecision"].iloc[[3, 5, 8]].tolist()
