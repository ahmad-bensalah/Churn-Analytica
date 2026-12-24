"""Explanations: SHAP values for the selected model, and IF-THEN rules from a small tree."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from churn.features import CATEGORICAL, NUMERIC

# ---------------------------------------------------------------- SHAP


def _source_feature(name: str) -> str:
    """Map a one-hot column back to its source column: 'Contract_Two year' -> 'Contract'."""
    for col in CATEGORICAL:
        if name.startswith(col + "_"):
            return col
    return name


class Explainer:
    """SHAP values in log-odds, for a fitted preprocessing + classifier pipeline."""

    def __init__(self, pipeline: Pipeline, background: pd.DataFrame, seed: int = 42):
        self.prep = pipeline.named_steps["prep"]
        self.clf = pipeline.named_steps["clf"]
        self.names = list(self.prep.get_feature_names_out())
        bg = self.prep.transform(background.sample(min(len(background), 500), random_state=seed))
        if isinstance(self.clf, LogisticRegression):
            self._explainer = shap.LinearExplainer(self.clf, bg)
        else:
            self._explainer = shap.TreeExplainer(self.clf, bg, model_output="raw")

    def values(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP value per one-hot column, one row per customer."""
        sv = self._explainer.shap_values(self.prep.transform(X))
        if isinstance(sv, list):  # older SHAP: one array per class
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        return pd.DataFrame(sv, columns=self.names, index=X.index)

    def by_feature(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP values summed back to the original columns."""
        v = self.values(X)
        return v.T.groupby(_source_feature).sum().T

    def explain_one(self, row: pd.DataFrame, top: int = 6) -> pd.DataFrame:
        """The largest contributions for one customer, with the customer's value."""
        contrib = self.by_feature(row).iloc[0]
        order = contrib.abs().sort_values(ascending=False).index[:top]
        return pd.DataFrame(
            {
                "feature": order,
                "value": [row.iloc[0][f] for f in order],
                "shap": contrib[order].values,
            }
        )


def global_importance(explainer: Explainer, X: pd.DataFrame) -> pd.Series:
    """Mean absolute SHAP value per original column, largest first."""
    return explainer.by_feature(X).abs().mean().sort_values(ascending=False)


def pick_examples(y_true, proba, threshold: float) -> dict[str, int]:
    """Positions of three customers worth explaining.

    - caught: the riskiest customer who did leave;
    - missed: the churner with the highest score still under the threshold;
    - safe: the customer who stayed with the lowest score.
    """
    y = np.asarray(y_true)
    p = np.asarray(proba)
    churn, stay = np.where(y == 1)[0], np.where(y == 0)[0]
    missed = churn[p[churn] < threshold]
    out = {"caught": int(churn[np.argmax(p[churn])]), "safe": int(stay[np.argmin(p[stay])])}
    if len(missed):
        out["missed"] = int(missed[np.argmax(p[missed])])
    return out


# ---------------------------------------------------------------- rules


def _rule_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    feature_name_combiner=lambda f, c: f"{f}={c}",
                ),
                CATEGORICAL,
            ),
        ],
        verbose_feature_names_out=False,
    )


def fit_rule_tree(X, y, max_depth: int = 4, min_leaf: int = 100, seed: int = 42) -> Pipeline:
    """A shallow tree on readable features (raw numbers, one column per category)."""
    tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_leaf, random_state=seed)
    return Pipeline([("prep", _rule_preprocessor()), ("tree", tree)]).fit(X, y)


def _condition(name: str, threshold: float, left: bool) -> str:
    if "=" in name:  # a one-hot column: <= 0.5 means "not this value"
        col, val = name.split("=", 1)
        return f"{col} is {val}" if not left else f"{col} is not {val}"
    return f"{name} <= {threshold:g}" if left else f"{name} > {threshold:g}"


def extract_rules(pipe: Pipeline) -> list[dict]:
    """One rule per leaf: the conditions on the path to it."""
    t = pipe.named_steps["tree"].tree_
    names = pipe.named_steps["prep"].get_feature_names_out()
    rules = []

    def walk(node: int, conds: list[str]) -> None:
        if t.children_left[node] == -1:
            rules.append({"leaf": node, "conditions": conds})
            return
        name, thr = names[t.feature[node]], round(float(t.threshold[node]), 2)
        walk(t.children_left[node], conds + [_condition(name, thr, left=True)])
        walk(t.children_right[node], conds + [_condition(name, thr, left=False)])

    walk(0, [])
    return rules


def _simplify(conds: list[str]) -> list[str]:
    """Merge repeated bounds on one numeric column into the tightest one."""
    out, bounds = [], {}
    for c in conds:
        for op in (" <= ", " > "):
            if op in c and " is " not in c:
                col, v = c.split(op)
                bounds.setdefault((col, op), []).append(float(v))
                break
        else:
            out.append(c)
    for (col, op), vals in bounds.items():
        v = min(vals) if op == " <= " else max(vals)
        out.append(f"{col}{op}{v:g}")
    return out


def score_rules(pipe: Pipeline, X_train, y_train, X_test, y_test, min_rate: float) -> list[dict]:
    """Churn rate and support of each leaf on train and on test.

    Rules are kept when their churn rate on the training set is at least
    `min_rate`. The test columns show whether the rule still holds on
    customers the tree never saw.
    """
    tree, prep = pipe.named_steps["tree"], pipe.named_steps["prep"]
    leaf_tr = tree.apply(prep.transform(X_train))
    leaf_te = tree.apply(prep.transform(X_test))
    ytr, yte = np.asarray(y_train), np.asarray(y_test)
    out = []
    for r in extract_rules(pipe):
        mtr, mte = leaf_tr == r["leaf"], leaf_te == r["leaf"]
        if not mtr.any():
            continue
        rate_tr = float(ytr[mtr].mean())
        if rate_tr < min_rate:
            continue
        out.append(
            {
                "rule": " AND ".join(_simplify(r["conditions"])),
                "train_customers": int(mtr.sum()),
                "train_churn_rate": rate_tr,
                "test_customers": int(mte.sum()),
                "test_churn_rate": float(yte[mte].mean()) if mte.any() else None,
                "test_churners_covered": int(yte[mte].sum()),
            }
        )
    return sorted(out, key=lambda r: -r["train_churn_rate"])
