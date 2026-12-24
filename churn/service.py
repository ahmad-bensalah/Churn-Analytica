"""What the app needs: load the artifacts of the last run and score one customer."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from churn import features, io, quality


class MissingArtifactsError(FileNotFoundError):
    pass


@dataclass
class Service:
    model: object
    model_name: str
    threshold: float
    explainer: object
    segments: object
    customers: pd.DataFrame  # every customer, cleaned, indexed by CustomerID
    test: pd.DataFrame  # test set: CustomerID, churn, proba, segment
    metrics: dict
    costs: dict

    def score(self, customer_id: str) -> dict:
        row = self.customers.loc[[customer_id]]
        X, _ = features.split_xy(row.reset_index())
        risk = float(self.model.predict_proba(X)[0, 1])
        seg = int(self.segments.predict(features.add_features(row.reset_index()))[0])
        profile = self.segments.describe(seg)
        reasons = self.explainer.explain_one(X)
        return {
            "customer": customer_id,
            "risk": risk,
            "flagged": risk >= self.threshold,
            "churned": int(row[features.TARGET].iloc[0]),
            "reasons": reasons,
            "segment": seg,
            "segment_name": profile["name"],
            "segment_description": profile["description"],
            "segment_churn_rate": profile["churn_rate"],
            "action": profile["action"],
        }


def load(artifacts="artifacts", reports="reports", data_dir="data") -> Service:
    artifacts, reports = Path(artifacts), Path(reports)
    needed = ["model.joblib", "explainer.joblib", "segments.joblib", "test_predictions.csv"]
    missing = [n for n in needed if not (artifacts / n).exists()]
    if missing:
        raise MissingArtifactsError(f"Missing {missing} in {artifacts}/. Run: python -m churn run")
    bundle = joblib.load(artifacts / "model.joblib")
    metrics = json.loads((reports / "metrics.json").read_text())
    customers = quality.clean(io.load(data_dir)).set_index(io.KEY)
    return Service(
        model=bundle["model"],
        model_name=bundle["name"],
        threshold=bundle["threshold"],
        explainer=joblib.load(artifacts / "explainer.joblib"),
        segments=joblib.load(artifacts / "segments.joblib"),
        customers=customers,
        test=pd.read_csv(artifacts / "test_predictions.csv"),
        metrics=metrics,
        costs=metrics["selected"]["costs"],
    )
