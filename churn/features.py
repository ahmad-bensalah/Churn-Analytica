"""Model features, the target, and the guard that keeps leaky columns out."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Churn Value"

# Columns that are known only after the customer left, or that are built from
# the target. A model trained on them would look excellent and be useless.
LEAKY_COLUMNS: dict[str, str] = {
    "Churn Label": "The target itself, as Yes/No.",
    "Churn Reason": "Filled in only after a customer leaves: empty for every customer who stayed.",
    "Churn Score": (
        "Output of IBM's own churn model. Every churner scores 65 or more and no "
        "customer who stayed scores above 80, so it nearly gives the answer."
    ),
    "Churn Score Category": "A binned copy of Churn Score.",
    "CLTV": (
        "Customer lifetime value from an undocumented vendor formula, computed at an "
        "unknown date. A lifetime value can use how long the customer actually stayed, "
        "so it cannot be shown to be free of the outcome."
    ),
    "CLTV Category": "A binned copy of CLTV.",
}

# Columns left out for other reasons. They do not leak, but they add nothing
# or cannot be trusted.
DROPPED_COLUMNS: dict[str, str] = {
    "CustomerID": "An identifier, not a property of the customer.",
    "Count": "Always 1.",
    "Country": "Always United States.",
    "State": "Always California.",
    "City": "1,129 values for 7,043 customers: too sparse to learn from.",
    "Zip Code": "1,652 values: too sparse, and latitude and longitude carry the location.",
    "Lat Long": "The same values as Latitude and Longitude, as text.",
    "Population": "The source gives up to five different populations for the same zip code.",
}

OPTIONAL_SERVICES = [
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
]

NUMERIC = [
    "Tenure Months",
    "Monthly Charges",
    "Total Charges",
    "Latitude",
    "Longitude",
    "N Services",
]

CATEGORICAL = [
    "Gender",
    "Senior Citizen",
    "Partner",
    "Dependents",
    "Phone Service",
    "Multiple Lines",
    "Internet Service",
    *OPTIONAL_SERVICES,
    "Contract",
    "Paperless Billing",
    "Payment Method",
]

FEATURES = NUMERIC + CATEGORICAL


class LeakageError(ValueError):
    """Raised when a leaky column reaches the model."""


def assert_no_leakage(columns) -> None:
    """Fail if any leaky or dropped column, or the target, is among the features."""
    bad = sorted(set(columns) & (set(LEAKY_COLUMNS) | set(DROPPED_COLUMNS) | {TARGET}))
    if bad:
        raise LeakageError(f"Columns not allowed as features: {bad}")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered columns. N Services counts the optional services a customer has."""
    out = df.copy()
    out["N Services"] = (out[OPTIONAL_SERVICES] == "Yes").sum(axis=1)
    return out


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return the feature table and the target, after the leakage check."""
    df = add_features(df)
    X = df[FEATURES].copy()
    assert_no_leakage(X.columns)
    y = df[TARGET].astype(int)
    return X, y


def make_preprocessor() -> ColumnTransformer:
    """Scale numbers and one-hot encode categories. Fitted inside each CV fold."""
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            (
                "cat",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
                CATEGORICAL,
            ),
        ],
        verbose_feature_names_out=False,
    )
