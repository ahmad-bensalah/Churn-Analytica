"""The end-to-end run: load, clean, split, evaluate, segment, write reports."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from churn import evaluate, features, io, models, plots, quality, segments
from churn.config import load_config

log = logging.getLogger("churn")


def run(
    data_dir="data", config_path="config.yaml", reports_dir="reports", artifacts_dir="artifacts"
):
    cfg = load_config(config_path)
    seed = cfg["seed"]
    reports, artifacts = Path(reports_dir), Path(artifacts_dir)
    reports.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)

    log.info("Loading data from %s", data_dir)
    raw = io.load_raw(data_dir)
    merged = io.merge(raw)

    log.info("Running quality checks")
    checks, missing, outliers, df = quality.run_checks(raw, merged)
    quality.write_report(checks, missing, outliers, len(df), reports / "quality.md")
    quality.raise_on_failure(checks)
    X, y = features.split_xy(df)

    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, df[io.KEY], test_size=cfg["test_size"], stratify=y, random_state=seed
    )
    metrics: dict = {
        "data": {
            "customers": int(len(df)),
            "churners": int(y.sum()),
            "churn_rate": float(y.mean()),
            "features": len(features.FEATURES),
        },
        "quality": {
            k: v for k, v in quality.summary(checks).items() if k in ("pass", "warn", "fail")
        },
        "split": {
            "train": int(len(y_train)),
            "test": int(len(y_test)),
            "train_churn_rate": float(y_train.mean()),
            "test_churn_rate": float(y_test.mean()),
            "n_folds": cfg["n_folds"],
            "seed": seed,
        },
        "cv": {},
        "test": {},
    }

    costs = cfg["costs"]
    oof_by_model, test_by_model, fitted_by_model = {}, {}, {}
    for name in models.MODEL_NAMES:
        log.info("Cross-validating %s", name)
        model = models.make_model(name, seed)
        oof, fold_id = evaluate.cross_validate(model, X_train, y_train, cfg["n_folds"], seed)
        threshold = evaluate.choose_threshold(y_train, oof, costs)
        folds = evaluate.fold_metrics(y_train, oof, fold_id)
        yt = np.asarray(y_train)
        for k, fold in enumerate(folds):
            fold.update(evaluate.threshold_metrics(yt[fold_id == k], oof[fold_id == k], threshold))
        metrics["cv"][name] = {"threshold": threshold, **evaluate.summarize(folds)}

        fitted = model.fit(X_train, y_train)
        proba = fitted.predict_proba(X_test)[:, 1]
        metrics["test"][name] = {
            **evaluate.ranking_metrics(y_test, proba),
            **evaluate.threshold_metrics(y_test, proba, threshold),
            "profit_per_customer": evaluate.profit(y_test, proba, threshold, costs),
        }
        oof_by_model[name], test_by_model[name], fitted_by_model[name] = oof, proba, fitted
        joblib.dump(fitted, artifacts / f"{name}.joblib")

    candidates = [m for m in models.MODEL_NAMES if m != "majority"]
    best = evaluate.select_model(metrics["cv"], candidates, order=candidates)
    threshold = metrics["cv"][best]["threshold"]
    proba = test_by_model[best]
    log.info("Selected %s at threshold %.2f", best, threshold)

    n_budget = cfg["call_budget"]
    budget_share = n_budget / len(df)
    metrics["selected"] = {
        "model": best,
        "rule": "best mean CV PR-AUC; a simpler model within one std of it is preferred",
        "threshold": threshold,
        "costs": costs,
        "profit_contact_all_test": evaluate.profit(y_test, proba, 0.0, costs),
        "gains_test": {f"{f:.2f}": evaluate.capture_at(y_test, proba, f) for f in cfg["gains_at"]},
        "call_budget": {
            "calls": n_budget,
            "customers": int(len(df)),
            "share": budget_share,
            "churners_caught_test": evaluate.capture_at(y_test, proba, budget_share),
            "precision_test": float(
                np.asarray(y_test)[np.argsort(-proba, kind="stable")][
                    : int(round(budget_share * len(y_test)))
                ].mean()
            ),
        },
    }

    figures = reports / "figures"
    plots.profit_curve(
        evaluate.profit_curve(y_train, oof_by_model[best], costs),
        threshold,
        figures / "profit_curve.png",
    )
    plots.gains_curve(evaluate.gains(y_test, proba), figures / "gains.png", cfg["gains_at"])
    plots.calibration(
        {m.replace("_", " "): (y_test, test_by_model[m]) for m in candidates},
        figures / "calibration.png",
    )
    pd.DataFrame({io.KEY: id_test.values, "churn": y_test.values, "proba": proba}).to_csv(
        artifacts / "test_predictions.csv", index=False
    )
    joblib.dump(
        {"model": fitted_by_model[best], "name": best, "threshold": threshold},
        artifacts / "model.joblib",
    )

    log.info("Fitting segments")
    seg_cfg = cfg["segments"]
    train_rows = df.loc[X_train.index]
    seg = segments.fit_segments(
        features.add_features(train_rows), (seg_cfg["k_min"], seg_cfg["k_max"]), seed
    )
    metrics["segments"] = {"k": seg.k, "silhouette": {str(k): v for k, v in seg.silhouette.items()}}
    joblib.dump(seg, artifacts / "segments.joblib")

    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    log.info("Wrote %s", reports / "metrics.json")
    return metrics
