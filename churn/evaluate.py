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
