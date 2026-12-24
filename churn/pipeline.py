"""The end-to-end run: load, clean, split, evaluate, segment, write reports."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from churn import evaluate, features, io, models, quality, segments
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

    for name in models.MODEL_NAMES:
        log.info("Cross-validating %s", name)
        model = models.make_model(name, seed)
        oof, fold_id = evaluate.cross_validate(model, X_train, y_train, cfg["n_folds"], seed)
        metrics["cv"][name] = evaluate.summarize(evaluate.fold_metrics(y_train, oof, fold_id))
        fitted = model.fit(X_train, y_train)
        metrics["test"][name] = evaluate.ranking_metrics(y_test, fitted.predict_proba(X_test)[:, 1])
        joblib.dump(fitted, artifacts / f"{name}.joblib")

    log.info("Fitting segments")
    seg_cfg = cfg["segments"]
    train_rows = df.loc[X_train.index]
    seg = segments.fit_segments(
        features.add_features(train_rows), (seg_cfg["k_min"], seg_cfg["k_max"]), seed
    )
    metrics["segments"] = {"k": seg.k, "silhouette": {str(k): v for k, v in seg.silhouette.items()}}
    joblib.dump(seg, artifacts / "segments.joblib")

    pd.DataFrame({io.KEY: id_test.values, "split": "test"}).to_csv(
        artifacts / "test_ids.csv", index=False
    )
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    log.info("Wrote %s", reports / "metrics.json")
    return metrics
