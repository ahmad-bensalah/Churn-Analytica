"""Customer segments with K-Means, the number of segments chosen by silhouette."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

CONTRACT_MONTHS = {"Month-to-month": 1, "One year": 12, "Two year": 24}

# Behaviour only: how long, how much, how many add-ons, how committed.
# CLTV is left out, as it is for the model (see features.py).
SEGMENT_FEATURES = ["Tenure Months", "Monthly Charges", "N Services", "Contract Months"]


def add_segment_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Contract Months"] = out["Contract"].map(CONTRACT_MONTHS)
    return out


@dataclass
class SegmentModel:
    scaler: StandardScaler
    kmeans: KMeans
    k: int
    silhouette: dict[int, float]
    profiles: pd.DataFrame | None = None
    columns: list[str] | None = None

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        Z = self.scaler.transform(add_segment_features(df)[self.columns or SEGMENT_FEATURES])
        return self.kmeans.predict(Z)

    def describe(self, segment: int) -> dict:
        return self.profiles.loc[segment].to_dict()


def fit_segments(
    df: pd.DataFrame, k_range=(2, 8), seed: int = 42, columns: list[str] | None = None
) -> SegmentModel:
    """Try each k, keep the one with the highest silhouette score."""
    X = add_segment_features(df)[columns or SEGMENT_FEATURES]
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    scores, models = {}, {}
    for k in range(k_range[0], k_range[1] + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
        scores[k] = float(silhouette_score(Z, km.labels_, random_state=seed))
        models[k] = km
    best = max(scores, key=scores.get)
    return SegmentModel(
        scaler=scaler, kmeans=models[best], k=best, silhouette=scores, columns=list(X.columns)
    )


def _words(p: pd.Series) -> str:
    tenure = p["tenure_median"]
    if tenure <= 12:
        t = f"new customers (median tenure {tenure:g} months)"
    elif tenure >= 48:
        t = f"long-standing customers (median tenure {tenure:g} months)"
    else:
        t = f"customers of a few years (median tenure {tenure:g} months)"
    bill = p["monthly_median"]
    b = "a low bill" if bill < 35 else "a high bill" if bill > 80 else "a mid-range bill"
    n = p["services_median"]
    services = f"{n:g} add-on service" + ("" if n == 1 else "s")
    if p["no_internet_share"] >= 0.5:
        services = f"phone only for {p['no_internet_share']:.0%} of them"
    return (
        f"{t.capitalize()}, {b} ({bill:.0f} USD a month), {services}. "
        f"Most common contract: {p['main_contract'].lower()} "
        f"({p['main_contract_share']:.0%})."
    )


def _action(p: pd.Series, base_rate: float) -> tuple[str, str]:
    """A short name and one retention action, from the segment's profile.

    The rules are written by hand: they encode a judgment, not a result.
    """
    risky = p["churn_rate"] > base_rate
    if risky and p["main_contract"] == "Month-to-month":
        return (
            "New and uncommitted",
            "In the first year, offer a discounted 12-month contract with three months "
            "of tech support included.",
        )
    if risky:
        return (
            "At risk on a contract",
            "Call before the contract ends and offer loyalty pricing for the renewal.",
        )
    if p["monthly_median"] > 80:
        return (
            "Loyal, high value",
            "Protect at renewal: a free add-on or a price lock before the contract ends. "
            "No blanket discount.",
        )
    return (
        "Loyal, low spend",
        "No retention spend. Offer internet add-ons when the contract renews.",
    )


def profile(df: pd.DataFrame, labels: np.ndarray, y: pd.Series) -> pd.DataFrame:
    """One row per segment: size, churn rate, medians, a plain description and an action."""
    d = add_segment_features(df).assign(segment=labels, churn=np.asarray(y))
    g = d.groupby("segment")
    contract = g["Contract"].agg(lambda s: s.value_counts(normalize=True).idxmax())
    share = g["Contract"].agg(lambda s: s.value_counts(normalize=True).max())
    prof = pd.DataFrame(
        {
            "customers": g.size(),
            "churn_rate": g["churn"].mean(),
            "tenure_median": g["Tenure Months"].median(),
            "monthly_median": g["Monthly Charges"].median(),
            "services_median": g["N Services"].median(),
            "main_contract": contract,
            "main_contract_share": share,
            "no_internet_share": g["Internet Service"].agg(lambda s: (s == "No").mean()),
        }
    )
    base = float(d["churn"].mean())
    prof["description"] = [_words(p) for _, p in prof.iterrows()]
    names_actions = [_action(p, base) for _, p in prof.iterrows()]
    prof["name"] = [n for n, _ in names_actions]
    prof["action"] = [a for _, a in names_actions]
    return prof
