"""The end-to-end run: load, clean, split, evaluate, segment, write reports."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from churn import errors, evaluate, explain, features, io, models, plots, quality, segments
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
            "numeric_features": len(features.NUMERIC),
            "categorical_features": len(features.CATEGORICAL),
            "mean_monthly_charges_churners": float(
                df.loc[df[features.TARGET] == 1, "Monthly Charges"].mean()
            ),
        },
        "quality": {
            **quality.summary(checks),
            "missing": {k: int(v) for k, v in missing["missing"].items()},
            "outliers": outliers.to_dict(orient="records"),
        },
        "leakage": {
            "excluded": features.LEAKY_COLUMNS,
            "dropped": features.DROPPED_COLUMNS,
            "churn_score_range": {
                str(k): {"min": int(g.min()), "max": int(g.max())}
                for k, g in df.groupby(features.TARGET)["Churn Score"]
            },
            "distinct_cities": int(df["City"].nunique()),
            "distinct_zip_codes": int(df["Zip Code"].nunique()),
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

    log.info("Explaining %s", best)
    explainer = explain.Explainer(fitted_by_model[best], X_train, seed)
    importance = explain.global_importance(explainer, X_test)
    plots.shap_global(importance, figures / "shap_global.png")
    examples = {}
    for label, pos in explain.pick_examples(y_test, proba, threshold).items():
        row = X_test.iloc[[pos]]
        expl = explainer.explain_one(row)
        cid = str(id_test.iloc[pos])
        title = f"Customer {cid} ({label}): risk {proba[pos]:.0%}, churned={int(y_test.iloc[pos])}"
        plots.shap_customer(expl, title, figures / f"shap_customer_{label}.png")
        examples[label] = {
            "customer": cid,
            "risk": float(proba[pos]),
            "churned": int(y_test.iloc[pos]),
            "contributions": [
                {"feature": r.feature, "value": str(r.value), "shap": float(r.shap)}
                for r in expl.itertuples()
            ],
        }
    metrics["explanations"] = {
        "global_importance": {k: float(v) for k, v in importance.items()},
        "examples": examples,
    }
    joblib.dump(explainer, artifacts / "explainer.joblib")

    log.info("Extracting decision-tree rules")
    rcfg = cfg["rules"]
    tree = explain.fit_rule_tree(X_train, y_train, rcfg["max_depth"], rcfg["min_leaf"], seed)
    rules = explain.score_rules(tree, X_train, y_train, X_test, y_test, rcfg["min_churn_rate"])
    metrics["rules"] = {**rcfg, "rules": rules}
    write_rules(rules, rcfg, float(y_test.mean()), reports / "rules.md")

    log.info("Fitting segments")
    seg_cfg = cfg["segments"]
    train_rows = features.add_features(df.loc[X_train.index])
    test_rows = features.add_features(df.loc[X_test.index])
    seg = segments.fit_segments(train_rows, (seg_cfg["k_min"], seg_cfg["k_max"]), seed)
    seg.profiles = segments.profile(train_rows, seg.kmeans.labels_, y_train)
    seg_test = seg.predict(test_rows)
    test_rate = pd.Series(np.asarray(y_test)).groupby(seg_test).agg(["mean", "size"])
    seg.profiles["test_customers"] = test_rate["size"].reindex(seg.profiles.index).fillna(0)
    seg.profiles["test_churn_rate"] = test_rate["mean"].reindex(seg.profiles.index)
    three = segments.SEGMENT_FEATURES[:3]
    seg3 = segments.fit_segments(train_rows, (seg_cfg["k_min"], seg_cfg["k_max"]), seed, three)
    metrics["segments"] = {
        "features": segments.SEGMENT_FEATURES,
        "without_contract_length": {
            "features": three,
            "k": seg3.k,
            "silhouette": {str(k): v for k, v in seg3.silhouette.items()},
        },
        "k": seg.k,
        "silhouette": {str(k): v for k, v in seg.silhouette.items()},
        "profiles": {
            str(i): {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
            for i, row in seg.profiles.iterrows()
        },
    }
    plots.segments(
        train_rows, seg.kmeans.labels_, seg.profiles, seg.silhouette, figures / "segments.png"
    )
    write_segments(seg, reports / "segments.md")
    joblib.dump(seg, artifacts / "segments.joblib")
    pd.DataFrame(
        {io.KEY: id_test.values, "churn": y_test.values, "proba": proba, "segment": seg_test}
    ).to_csv(artifacts / "test_predictions.csv", index=False)

    log.info("Analysing missed churners")
    test_frame = test_rows.assign(
        churn=np.asarray(y_test),
        proba=proba,
        segment=[f"{i}: {seg.profiles.loc[i, 'name']}" for i in seg_test],
        **{"Tenure band": errors.tenure_band(test_rows["Tenure Months"])},
    )
    groups = ["Contract", "Tenure band", "segment", "Internet Service", "Dependents"]
    tables = errors.analyse(test_frame, threshold, groups)
    n_churn = int(np.asarray(y_test).sum())
    n_missed = int(((proba < threshold) & (np.asarray(y_test) == 1)).sum())
    metrics["errors"] = {
        "threshold": threshold,
        "churners": n_churn,
        "missed": n_missed,
        "by": {
            g: {
                str(i): {k: (None if pd.isna(v) else float(v)) for k, v in row.items()}
                for i, row in t.iterrows()
            }
            for g, t in tables.items()
        },
    }
    (reports / "errors.md").write_text(errors.to_markdown(tables, threshold, n_missed, n_churn))

    (reports / "metrics.json").write_text(json.dumps(_round(metrics), indent=2) + "\n")
    log.info("Wrote %s", reports / "metrics.json")
    return metrics


def _round(obj, digits: int = 6):
    """Round floats so that reruns give the same file, whatever the thread scheduling."""
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, dict):
        return {k: _round(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v, digits) for v in obj]
    return obj


def write_rules(rules: list[dict], rcfg: dict, base_rate: float, path: Path) -> None:
    lines = [
        "# Churn rules from a shallow decision tree",
        "",
        f"A tree of depth {rcfg['max_depth']} with at least {rcfg['min_leaf']} customers per "
        "leaf, fitted on the training set only. Each rule is a leaf where at least "
        f"{rcfg['min_churn_rate']:.0%} of training customers left. The test columns check "
        f"the rule on customers the tree never saw. Test churn rate overall: {base_rate:.1%}.",
        "",
        "| Rule | Train customers | Train churn | Test customers | Test churn |",
        "|---|---|---|---|---|",
    ]
    for r in rules:
        test_rate = "n/a" if r["test_churn_rate"] is None else f"{r['test_churn_rate']:.1%}"
        lines.append(
            f"| IF {r['rule']} | {r['train_customers']} | {r['train_churn_rate']:.1%} "
            f"| {r['test_customers']} | {test_rate} |"
        )
    path.write_text("\n".join(lines) + "\n")


def write_segments(seg, path: Path) -> None:
    p = seg.profiles
    lines = [
        "# Customer segments",
        "",
        f"K-Means on {', '.join(segments.SEGMENT_FEATURES)}, standardised, fitted on the "
        f"training set. k = {seg.k} has the highest silhouette score "
        f"({seg.silhouette[seg.k]:.3f}) among k = {min(seg.silhouette)} to {max(seg.silhouette)}.",
        "",
        "| k | " + " | ".join(str(k) for k in seg.silhouette) + " |",
        "|---|" + "---|" * len(seg.silhouette),
        "| silhouette | " + " | ".join(f"{v:.3f}" for v in seg.silhouette.values()) + " |",
        "",
        "| Segment | Customers (train) | Churn (train) | Churn (test) | Description | Action |",
        "|---|---|---|---|---|---|",
    ]
    for i, r in p.iterrows():
        lines.append(
            f"| {i}: {r['name']} | {r['customers']} | {r['churn_rate']:.1%} "
            f"| {r['test_churn_rate']:.1%} | {r['description']} | {r['action']} |"
        )
    path.write_text("\n".join(lines) + "\n")
