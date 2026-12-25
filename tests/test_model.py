import json

import numpy as np

from shopper_intent.model import (
    evaluate,
    pick_threshold,
    save_metrics,
    train_and_evaluate,
)


def test_threshold_in_range(loaded):
    from shopper_intent.features import split_data, split_train_validation
    from shopper_intent.features import make_pipeline
    from shopper_intent.model import build_estimator

    X_train, _, y_train, _ = split_data(loaded)
    X_fit, X_val, y_fit, y_val = split_train_validation(X_train, y_train)
    model = make_pipeline(loaded, build_estimator())
    model.fit(X_fit, y_fit)
    threshold = pick_threshold(y_val, model.predict_proba(X_val)[:, 1])
    assert 0.0 < threshold < 1.0


def test_evaluate_keys():
    y = [0, 1, 0, 1]
    proba = np.array([0.1, 0.8, 0.3, 0.9])
    out = evaluate(y, proba, 0.5)
    assert out["f1"] == 1.0
    assert out["roc_auc"] == 1.0
    assert out["threshold"] == 0.5


def test_model_beats_baseline(loaded):
    metrics = train_and_evaluate(loaded)
    assert metrics["roc_auc"] > 0.85
    assert metrics["pr_auc"] > metrics["baseline"]["pr_auc"] + 0.3
    assert metrics["f1"] > 0.5
    assert metrics["test_rows"] == 2466


def test_save_metrics(tmp_path):
    path = save_metrics({"a": 1}, tmp_path / "m.json")
    assert json.loads(path.read_text()) == {"a": 1}
