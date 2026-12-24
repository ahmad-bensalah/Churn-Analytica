"""Customer segments with K-Means, the number of segments chosen by silhouette."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# Behaviour only. CLTV is left out, as it is for the model (see features.py).
SEGMENT_FEATURES = ["Tenure Months", "Monthly Charges", "N Services"]


@dataclass
class SegmentModel:
    scaler: StandardScaler
    kmeans: KMeans
    k: int
    silhouette: dict[int, float]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.kmeans.predict(self.scaler.transform(df[SEGMENT_FEATURES]))


def fit_segments(df: pd.DataFrame, k_range=(2, 8), seed: int = 42) -> SegmentModel:
    """Try each k, keep the one with the highest silhouette score."""
    scaler = StandardScaler().fit(df[SEGMENT_FEATURES])
    Z = scaler.transform(df[SEGMENT_FEATURES])
    scores, models = {}, {}
    for k in range(k_range[0], k_range[1] + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
        scores[k] = float(silhouette_score(Z, km.labels_, random_state=seed))
        models[k] = km
    best = max(scores, key=scores.get)
    return SegmentModel(scaler=scaler, kmeans=models[best], k=best, silhouette=scores)
