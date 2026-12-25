"""Model training, threshold selection and evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .data import TARGET
from .features import make_pipeline, split_data, split_train_validation

DEFAULT_THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.01), 2)


def build_estimator(random_state: int = 42) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.06,
        max_leaf_nodes=31,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=random_state,
    )


def pick_threshold(y_true: pd.Series, proba: np.ndarray) -> float:
    """Choose the probability cut-off with the best F1 on validation data."""
    scores = [(f1_score(y_true, (proba >= t).astype(int), zero_division=0), t) for t in DEFAULT_THRESHOLDS]
    best_score, best_threshold = max(scores)
    if best_score == 0:
        return 0.5
    return float(best_threshold)


def evaluate(y_true: pd.Series, proba: np.ndarray, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "threshold": round(float(threshold), 2),
    }


def train_and_evaluate(df: pd.DataFrame, random_state: int = 42) -> dict:
    """Train on 80% of the data, tune the cut-off, then score the held-out 20%."""
    X_train, X_test, y_train, y_test = split_data(df, random_state=random_state)
    X_fit, X_val, y_fit, y_val = split_train_validation(X_train, y_train, random_state=random_state)

    model = make_pipeline(df, build_estimator(random_state))
    model.fit(X_fit, y_fit)
    threshold = pick_threshold(y_val, model.predict_proba(X_val)[:, 1])

    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]

    metrics = evaluate(y_test, proba, threshold)
    metrics["rows"] = int(len(df))
    metrics["train_rows"] = int(len(X_train))
    metrics["test_rows"] = int(len(X_test))
    metrics["positive_rate"] = round(float(df[TARGET].mean()), 4)

    baseline_pred = np.zeros(len(y_test), dtype=int)
    metrics["baseline"] = {
        "rule": "predict no purchase for every session",
        "f1": round(float(f1_score(y_test, baseline_pred, zero_division=0)), 4),
        "roc_auc": 0.5,
        "pr_auc": round(float(df[TARGET].mean()), 4),
    }
    return metrics


def save_metrics(metrics: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return path
