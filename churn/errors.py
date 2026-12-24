"""Where the model misses churners: false negatives on the test set, by group."""

from __future__ import annotations

import numpy as np
import pandas as pd

TENURE_BANDS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12", "13-24", "25-48", "49-72"]


def tenure_band(tenure: pd.Series) -> pd.Series:
    return pd.cut(tenure, TENURE_BANDS, labels=TENURE_LABELS).astype(str)


def false_negatives_by(frame: pd.DataFrame, group: str) -> pd.DataFrame:
    """Per group: customers, churners, churners missed, miss rate, share of all misses.

    `frame` needs the columns churn (0/1), flagged (bool) and the group column.
    """
    churners = frame[frame["churn"] == 1]
    missed = churners[~churners["flagged"]]
    g = frame.groupby(group, observed=True)
    out = pd.DataFrame(
        {
            "customers": g.size(),
            "churn_rate": g["churn"].mean(),
            "churners": churners.groupby(group, observed=True).size(),
            "missed": missed.groupby(group, observed=True).size(),
            "mean_risk_of_missed": missed.groupby(group, observed=True)["proba"].mean(),
        }
    ).fillna({"churners": 0, "missed": 0})
    out["miss_rate"] = out["missed"] / out["churners"].replace(0, np.nan)
    out["share_of_misses"] = out["missed"] / max(len(missed), 1)
    return out.astype({"churners": int, "missed": int})


def analyse(test: pd.DataFrame, threshold: float, groups: list[str]) -> dict[str, pd.DataFrame]:
    frame = test.assign(flagged=test["proba"] >= threshold)
    return {g: false_negatives_by(frame, g) for g in groups}


def to_markdown(tables: dict[str, pd.DataFrame], threshold: float, n_missed: int, n_churn: int):
    lines = [
        "# Where the model misses churners",
        "",
        f"Test set, selected model, threshold {threshold:.2f}. The model misses {n_missed} "
        f"of {n_churn} churners ({n_missed / n_churn:.1%}). A miss is a customer who left "
        "with a score under the threshold.",
        "",
    ]
    for group, t in tables.items():
        lines += [
            f"## By {group}",
            "",
            "| " + group + " | Customers | Churn rate | Churners | Missed | Miss rate "
            "| Share of misses | Mean score of missed |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for idx, r in t.iterrows():
            miss_rate = "n/a" if pd.isna(r["miss_rate"]) else f"{r['miss_rate']:.1%}"
            risk = "n/a" if pd.isna(r["mean_risk_of_missed"]) else f"{r['mean_risk_of_missed']:.2f}"
            lines.append(
                f"| {idx} | {int(r['customers'])} | {r['churn_rate']:.1%} | {int(r['churners'])} "
                f"| {int(r['missed'])} | {miss_rate} | {r['share_of_misses']:.1%} | {risk} |"
            )
        lines.append("")
    return "\n".join(lines)
