"""Cleaning rules applied before modelling."""

from __future__ import annotations

import pandas as pd


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the types the CSV files get wrong.

    Total Charges is read as text because 11 rows hold a blank. All 11 are
    customers with a tenure of 0 months: they have not been billed yet, so
    their total is 0, not unknown.
    """
    out = df.copy()
    total = pd.to_numeric(out["Total Charges"].astype(str).str.strip(), errors="coerce")
    new_customer = total.isna() & (out["Tenure Months"] == 0)
    out["Total Charges"] = total.mask(new_customer, 0.0)
    return out
