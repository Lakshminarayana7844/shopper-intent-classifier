import pandas as pd
import pytest

from shopper_intent.data import EXPECTED_ROWS, TARGET, load_data, split_columns


def test_load_data_shape(data_path):
    df = load_data(data_path)
    assert len(df) == EXPECTED_ROWS
    assert TARGET in df.columns


def test_target_is_binary(data_path):
    df = load_data(data_path)
    assert set(df[TARGET].unique()) == {0, 1}
    assert 0.10 < df[TARGET].mean() < 0.20


def test_split_columns(data_path):
    df = load_data(data_path)
    numeric, categorical = split_columns(df)
    assert "PageValues" in numeric
    assert "Month" in categorical
    assert "VisitorType" in categorical
    assert set(numeric) | set(categorical) == set(df.columns) - {TARGET}


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "nope.csv")
