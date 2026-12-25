"""Loading and validating the online shoppers dataset."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

TARGET = "Revenue"
EXPECTED_ROWS = 12330
REQUIRED_COLUMNS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
    "Revenue",
]


def load_data(path: str | Path) -> pd.DataFrame:
    """Load the CSV and return a frame with the target as 0/1 integers."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"dataset not found: {path}")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if TARGET not in df.columns:
        raise ValueError(f"target column {TARGET!r} not found")

    revenue = df[TARGET]
    if revenue.dtype == bool:
        df[TARGET] = revenue.astype(int)
    else:
        df[TARGET] = revenue.astype(str).str.strip().str.lower().map(
            {"true": 1, "1": 1, "false": 0, "0": 0}
        )
    if df[TARGET].isna().any():
        raise ValueError("target column contains values that are not true/false")
    df[TARGET] = df[TARGET].astype(int)

    for col in ("Weekend",):
        if df[col].dtype == bool:
            df[col] = df[col].astype(int)
    return df


def split_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) feature column names."""
    features = [c for c in df.columns if c != TARGET]
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in features if c not in numeric]
    return numeric, categorical
