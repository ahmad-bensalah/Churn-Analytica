"""Figures written to reports/figures/."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402

INK = "#1f2933"
ACCENT = "#2f6f8f"
WARM = "#c2410c"
PALETTE = ["#2f6f8f", "#c2410c", "#5b8c3a", "#7c5295", "#8a6d1d"]


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def calibration(curves: dict[str, tuple], path: Path) -> None:
    """curves: label -> (y_true, proba)."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="Perfect calibration")
    for (label, (y, p)), color in zip(curves.items(), PALETTE, strict=False):
        frac, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac, marker="o", ms=4, color=color, label=label)
    _style(ax, "Calibration on the test set", "Predicted churn probability", "Observed churn rate")
    ax.legend(frameon=False, fontsize=9)
    save(fig, path)


def profit_curve(curve: pd.DataFrame, threshold: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(curve["threshold"], curve["profit"], color=ACCENT)
    best = curve.loc[curve["threshold"].sub(threshold).abs().idxmin()]
    ax.axvline(threshold, color=WARM, ls="--", lw=1)
    ax.annotate(
        f"threshold {threshold:.2f}\n{best['profit']:.1f} USD per customer",
        (threshold, best["profit"]),
        xytext=(12, -70),
        textcoords="offset points",
        color=WARM,
    )
    ax.axhline(0, color="grey", lw=0.8)
    _style(
        ax,
        "Expected value per customer vs threshold (out-of-fold, training set)",
        "Decision threshold",
        "Net value per customer (USD)",
    )
    save(fig, path)


def gains_curve(g: pd.DataFrame, path: Path, marks=(0.1, 0.2, 0.3)) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(g["contacted"], g["churners_caught"], color=ACCENT, label="Model")
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="Random order")
    for m in marks:
        row = g.iloc[int(round(m * len(g))) - 1]
        ax.plot(row["contacted"], row["churners_caught"], "o", color=WARM)
        ax.annotate(
            f"top {m:.0%}: {row['churners_caught']:.0%}",
            (row["contacted"], row["churners_caught"]),
            xytext=(8, -14),
            textcoords="offset points",
            fontsize=9,
        )
    _style(
        ax,
        "Cumulative gains on the test set",
        "Share of customers contacted",
        "Share of churners caught",
    )
    ax.legend(frameon=False, loc="lower right")
    save(fig, path)


def shap_global(importance: pd.Series, path: Path, top: int = 12) -> None:
    imp = importance.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp.index, imp.values, color=ACCENT)
    _style(ax, "What drives the churn score (test set)", "Mean |SHAP value| (log-odds)", "")
    ax.grid(axis="y", alpha=0)
    save(fig, path)


def shap_customer(expl: pd.DataFrame, title: str, path: Path) -> None:
    e = expl[::-1]
    colors = [WARM if v > 0 else ACCENT for v in e["shap"]]
    labels = [
        f"{f} = {v:g}" if isinstance(v, int | float) else f"{f} = {v}"
        for f, v in zip(e["feature"], e["value"], strict=True)
    ]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(labels, e["shap"], color=colors)
    ax.axvline(0, color="grey", lw=0.8)
    _style(ax, title, "SHAP value (log-odds): orange raises the risk, blue lowers it", "")
    ax.grid(axis="y", alpha=0)
    save(fig, path)


def segments(df: pd.DataFrame, labels, profiles: pd.DataFrame, silhouette: dict, path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1, 2]})
    ks = list(silhouette)
    ax1.plot(ks, list(silhouette.values()), marker="o", color=ACCENT)
    best = max(silhouette, key=silhouette.get)
    ax1.plot(best, silhouette[best], "o", ms=10, mfc="none", color=WARM)
    _style(ax1, "Silhouette by k", "k (number of segments)", "Silhouette score")
    for i, r in profiles.iterrows():
        m = labels == i
        ax2.scatter(
            df.loc[m, "Tenure Months"],
            df.loc[m, "Monthly Charges"],
            s=6,
            alpha=0.4,
            color=PALETTE[i % len(PALETTE)],
            label=f"{i}: {r['name']} ({r['churn_rate']:.0%} churn)",
        )
    _style(ax2, "Segments (training set)", "Tenure (months)", "Monthly charges (USD)")
    ax2.legend(frameon=False, fontsize=9, markerscale=3, loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, path)
