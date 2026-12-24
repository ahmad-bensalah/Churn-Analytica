"""Load the five Telco CSV files and merge them into one table, one row per customer."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

KEY = "CustomerID"

# File stem -> short name. The stems are the English names of the original files.
FILES = {
    "demographics": "Telecom_Demographics.csv",
    "location": "Telecom_Location.csv",
    "services": "Telecom_Services.csv",
    "status": "Telecom_Status.csv",
    "population": "Telecom_Population.csv",
}

# Columns repeated in several files. They are kept from the first file only.
_REPEATED = ["Count"]


class MergeError(ValueError):
    """Raised when a join would lose or duplicate customers."""


def load_raw(data_dir: str | Path = "data") -> dict[str, pd.DataFrame]:
    """Read the five CSV files as they are, with no cleaning."""
    data_dir = Path(data_dir)
    raw = {}
    for name, filename in FILES.items():
        path = data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing data file: {path}")
        raw[name] = pd.read_csv(path)
    return raw


def population_by_zip(population: pd.DataFrame) -> pd.DataFrame:
    """One population value per zip code.

    The population file has one row per customer, not per zip code, and the
    same zip code can carry up to five different values. Joining it on zip
    code as it is would multiply rows. The median per zip code is used, since
    it is not pulled by the few very large values.
    """
    return population.groupby("Zip Code", as_index=False)["Population"].median()


def _check_one_to_one(left: pd.DataFrame, right: pd.DataFrame, name: str) -> None:
    if left[KEY].duplicated().any():
        raise MergeError(f"Duplicate {KEY} before joining {name}")
    if right[KEY].duplicated().any():
        raise MergeError(f"Duplicate {KEY} in {name}")
    missing = set(left[KEY]) ^ set(right[KEY])
    if missing:
        raise MergeError(f"{len(missing)} customers are in only one side of the {name} join")


def merge(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join the files on CustomerID, then add the population by zip code.

    Every join is checked: no customer may be lost and none may be duplicated.
    """
    df = raw["demographics"].copy()
    n = len(df)
    for name in ["location", "services", "status"]:
        right = raw[name].drop(columns=[c for c in _REPEATED if c in raw[name].columns])
        _check_one_to_one(df, right, name)
        df = df.merge(right, on=KEY, how="inner", validate="one_to_one")

    pop = population_by_zip(raw["population"])
    df = df.merge(pop, on="Zip Code", how="left", validate="many_to_one")

    if len(df) != n or df[KEY].duplicated().any():
        raise MergeError(f"Merged table has {len(df)} rows for {n} customers")
    return df


def load(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load and merge in one call."""
    return merge(load_raw(data_dir))
