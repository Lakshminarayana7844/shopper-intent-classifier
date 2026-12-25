from pathlib import Path

import pytest

from shopper_intent.data import load_data

DATA = Path(__file__).resolve().parents[1] / "data" / "online_shoppers_intention.csv"


@pytest.fixture(scope="session")
def data_path():
    return DATA


@pytest.fixture(scope="session")
def loaded():
    return load_data(DATA)
