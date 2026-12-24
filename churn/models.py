"""The candidate models, each a full pipeline from raw features to a probability."""

from __future__ import annotations

from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from churn.features import make_preprocessor

BASELINES = ["majority", "logistic_regression"]
MODEL_NAMES = ["majority", "logistic_regression", "random_forest", "lightgbm"]


def make_model(name: str, seed: int = 42) -> Pipeline:
    """Build a model by name.

    No class weights: the classes are left as they are so the probabilities
    stay calibrated, and the imbalance is handled by the decision threshold.
    """
    if name == "majority":
        clf = DummyClassifier(strategy="most_frequent")
    elif name == "logistic_regression":
        clf = LogisticRegression(max_iter=2000)
    elif name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, max_features="sqrt", n_jobs=-1, random_state=seed
        )
    elif name == "lightgbm":
        clf = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=seed,
            deterministic=True,
            force_row_wise=True,
            n_jobs=1,
            verbose=-1,
        )
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline([("prep", make_preprocessor()), ("clf", clf)])
