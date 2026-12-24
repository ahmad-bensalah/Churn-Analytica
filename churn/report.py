"""Markdown tables for the README, built from reports/metrics.json.

`python -m churn tables` prints them. A test checks that the README holds
them verbatim, so the README cannot drift from the last run.
"""

from __future__ import annotations

from churn.models import MODEL_NAMES

LABELS = {
    "majority": "Majority class (baseline)",
    "logistic_regression": "Logistic regression (baseline)",
    "random_forest": "Random Forest",
    "lightgbm": "LightGBM",
}
LOWER_IS_BETTER = {"brier"}


def _best(values: dict[str, float], metric: str, digits: int = 3) -> set[str]:
    """Every model tied for best once rounded as shown."""
    shown = {n: round(v, digits) for n, v in values.items()}
    target = (min if metric in LOWER_IS_BETTER else max)(shown.values())
    return {n for n, v in shown.items() if v == target}


def _cell(text: str, bold: bool) -> str:
    return f"**{text}**" if bold else text


def cv_table(m: dict) -> str:
    cv = m["cv"]
    metrics = ["roc_auc", "pr_auc", "brier", "precision", "recall"]
    trained = [n for n in MODEL_NAMES if n != "majority"]
    best = {k: _best({n: cv[n][k]["mean"] for n in MODEL_NAMES}, k) for k in metrics}
    rows = [
        "| Model | ROC-AUC | PR-AUC | Brier | Threshold | Precision | Recall |",
        "|---|---|---|---|---|---|---|",
    ]
    for n in MODEL_NAMES:
        cells = []
        for k in metrics:
            if n == "majority" and k in ("precision", "recall"):
                cells.append("n/a")
                continue
            v = cv[n][k]
            cells.append(_cell(f"{v['mean']:.3f} ± {v['std']:.3f}", n in best[k]))
        thr = f"{cv[n]['threshold']:.2f}" if n in trained else "n/a"
        rows.append(
            f"| {LABELS[n]} | {cells[0]} | {cells[1]} | {cells[2]} | {thr} | "
            f"{cells[3]} | {cells[4]} |"
        )
    return "\n".join(rows)


def test_table(m: dict) -> str:
    t = m["test"]
    metrics = ["roc_auc", "pr_auc", "brier", "precision", "recall", "profit_per_customer"]
    best = {
        k: _best({n: t[n][k] for n in MODEL_NAMES}, k, 2 if k == "profit_per_customer" else 3)
        for k in metrics
    }
    rows = [
        "| Model | ROC-AUC | PR-AUC | Brier | Precision | Recall | Net value per customer |",
        "|---|---|---|---|---|---|---|",
    ]
    for n in MODEL_NAMES:
        cells = []
        for k in metrics:
            if n == "majority" and k in ("precision", "recall"):
                cells.append("n/a")
                continue
            fmt = "{:.2f} USD" if k == "profit_per_customer" else "{:.3f}"
            cells.append(_cell(fmt.format(t[n][k]), n in best[k]))
        rows.append(f"| {LABELS[n]} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def tables(m: dict) -> str:
    return cv_table(m) + "\n\n" + test_table(m)
