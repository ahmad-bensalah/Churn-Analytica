"""The committed reports/metrics.json has the shape the README and the app rely on."""

import json

from churn import models
from tests.conftest import ROOT

METRICS = json.loads((ROOT / "reports" / "metrics.json").read_text())


def test_top_level_sections():
    for key in [
        "data",
        "quality",
        "split",
        "cv",
        "test",
        "selected",
        "explanations",
        "rules",
        "segments",
        "errors",
    ]:
        assert key in METRICS


def test_every_model_has_cv_mean_and_std():
    for name in models.MODEL_NAMES:
        cv = METRICS["cv"][name]
        for metric in ["roc_auc", "pr_auc", "brier", "precision", "recall"]:
            assert set(cv[metric]) == {"mean", "std"}
        assert 0 < cv["threshold"] < 1


def test_every_model_has_test_metrics():
    for name in models.MODEL_NAMES:
        t = METRICS["test"][name]
        for metric in ["roc_auc", "pr_auc", "brier", "precision", "recall", "profit_per_customer"]:
            assert metric in t


def test_quality_has_no_failure():
    assert METRICS["quality"]["fail"] == 0


def test_split_adds_up():
    s = METRICS["split"]
    assert s["train"] + s["test"] == METRICS["data"]["customers"]
