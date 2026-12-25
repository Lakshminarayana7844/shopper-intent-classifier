import numpy as np
import pandas as pd

from shopper_intent.data import TARGET
from shopper_intent.features import build_preprocessor, split_data


def test_preprocessor_output_is_finite(data_path, loaded):
    prep = build_preprocessor(loaded)
    X = loaded.drop(columns=[TARGET]).head(200)
    out = prep.fit_transform(X)
    assert out.shape[0] == 200
    assert np.isfinite(out).all()


def test_split_is_stratified(data_path, loaded):
    X_train, X_test, y_train, y_test = split_data(loaded)
    assert abs(y_train.mean() - y_test.mean()) < 0.01
    assert len(X_train) + len(X_test) == len(loaded)
    assert TARGET not in X_train.columns
