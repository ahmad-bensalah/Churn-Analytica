"""Cross-validation and test metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold


def ranking_metrics(y_true, proba) -> dict[str, float]:
    """Metrics that do not depend on a threshold."""
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
    }


def summarize(folds: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Mean and standard deviation of each metric over the folds."""
    frame = pd.DataFrame(folds)
    return {
        col: {"mean": float(frame[col].mean()), "std": float(frame[col].std(ddof=1))}
        for col in frame.columns
    }


def cross_validate(model, X: pd.DataFrame, y: pd.Series, n_folds: int = 5, seed: int = 42):
    """Stratified k-fold on the training set.

    Returns the out-of-fold probabilities (one per training row, each predicted
    by a model that did not see it) and the fold index of each row.
    """
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    fold_id = np.zeros(len(y), dtype=int)
    for k, (tr, va) in enumerate(cv.split(X, y)):
        fitted = clone(model).fit(X.iloc[tr], y.iloc[tr])
        oof[va] = fitted.predict_proba(X.iloc[va])[:, 1]
        fold_id[va] = k
    return oof, fold_id


def fold_metrics(y: pd.Series, oof: np.ndarray, fold_id: np.ndarray) -> list[dict[str, float]]:
    """Ranking metrics computed on each fold separately."""
    y = np.asarray(y)
    return [ranking_metrics(y[fold_id == k], oof[fold_id == k]) for k in np.unique(fold_id)]


def threshold_metrics(y_true, proba, threshold: float) -> dict[str, float]:
    """Precision, recall and share contacted at one threshold."""
    y_true = np.asarray(y_true)
    pred = np.asarray(proba) >= threshold
    tp = int((pred & (y_true == 1)).sum())
    fp = int((pred & (y_true == 0)).sum())
    fn = int((~pred & (y_true == 1)).sum())
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "contacted_share": float(pred.mean()),
    }


def profit(y_true, proba, threshold: float, costs: dict) -> float:
    """Net value per customer of contacting everyone above the threshold.

    Each contact costs `offer_cost`. A contacted churner stays with
    probability `save_rate`, which keeps `value_lost`. Doing nothing is 0.
    """
    y_true = np.asarray(y_true)
    pred = np.asarray(proba) >= threshold
    tp = (pred & (y_true == 1)).sum()
    contacted = pred.sum()
    gain = tp * costs["save_rate"] * costs["value_lost"] - contacted * costs["offer_cost"]
    return float(gain / len(y_true))


def profit_curve(y_true, proba, costs: dict, grid=None) -> pd.DataFrame:
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2) if grid is None else grid
    return pd.DataFrame(
        {"threshold": grid, "profit": [profit(y_true, proba, t, costs) for t in grid]}
    )


def choose_threshold(y_true, proba, costs: dict) -> float:
    """The threshold with the highest profit per customer."""
    curve = profit_curve(y_true, proba, costs)
    return float(curve.loc[curve["profit"].idxmax(), "threshold"])


def gains(y_true, proba) -> pd.DataFrame:
    """Share of churners caught when contacting the riskiest fraction of customers."""
    y_true = np.asarray(y_true)
    order = np.argsort(-np.asarray(proba), kind="stable")
    caught = np.cumsum(y_true[order]) / y_true.sum()
    frac = np.arange(1, len(y_true) + 1) / len(y_true)
    return pd.DataFrame({"contacted": frac, "churners_caught": caught})


def capture_at(y_true, proba, fraction: float) -> float:
    """Share of churners in the top `fraction` of customers by risk."""
    y_true = np.asarray(y_true)
    n = int(round(fraction * len(y_true)))
    order = np.argsort(-np.asarray(proba), kind="stable")[:n]
    return float(y_true[order].sum() / y_true.sum())


def select_model(cv: dict, candidates: list[str], order: list[str]) -> str:
    """Pick the model with the best mean CV PR-AUC, then prefer a simpler one.

    A simpler model (earlier in `order`) wins if its mean PR-AUC is within one
    standard deviation of the best: the folds cannot tell them apart.
    """
    best = max(candidates, key=lambda m: cv[m]["pr_auc"]["mean"])
    floor = cv[best]["pr_auc"]["mean"] - cv[best]["pr_auc"]["std"]
    for name in order:
        if name in candidates and cv[name]["pr_auc"]["mean"] >= floor:
            return name
    return best
