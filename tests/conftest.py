from pathlib import Path

import pytest

from churn import io, quality

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


@pytest.fixture(scope="session")
def raw():
    return io.load_raw(DATA)


@pytest.fixture(scope="session")
def merged(raw):
    return io.merge(raw)


@pytest.fixture(scope="session")
def clean(merged):
    return quality.clean(merged)


@pytest.fixture
def raw_copy(raw):
    return {k: v.copy() for k, v in raw.items()}
