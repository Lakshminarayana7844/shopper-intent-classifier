"""Feature preparation for the purchase-intent model."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import TARGET, split_columns


def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    """Scale numeric features and one-hot encode the categorical ones."""
    numeric, categorical = split_columns(df)
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        remainder="drop",
    )


def make_pipeline(df: pd.DataFrame, estimator) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(df)), ("model", estimator)])


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split so the purchase rate matches on both sides."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def split_train_validation(
    X: pd.DataFrame, y: pd.Series, validation_size: float = 0.25, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Carve a validation slice out of the training data for threshold tuning."""
    return train_test_split(
        X, y, test_size=validation_size, random_state=random_state, stratify=y
    )
