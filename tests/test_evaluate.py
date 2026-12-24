import numpy as np
import pandas as pd
import pytest

from churn import evaluate, features, models

COSTS = {"offer_cost": 50, "value_lost": 900, "save_rate": 0.3}


@pytest.fixture(scope="module")
def sample(clean):
    small = clean.sample(800, random_state=0)
    return features.split_xy(small)


def test_ranking_metrics_keys_and_ranges():
    y = np.array([0, 0, 1, 1])
    m = evaluate.ranking_metrics(y, np.array([0.1, 0.4, 0.35, 0.8]))
    assert set(m) == {"roc_auc", "pr_auc", "brier"}
    assert m["roc_auc"] == pytest.approx(0.75)
    assert all(0 <= v <= 1 for v in m.values())


def test_summarize_gives_mean_and_std():
    s = evaluate.summarize([{"a": 1.0}, {"a": 3.0}])
    assert s == {"a": {"mean": 2.0, "std": pytest.approx(np.sqrt(2))}}


def test_cross_validate_shapes(sample):
    X, y = sample
    model = models.make_model("logistic_regression")
    oof, fold_id = evaluate.cross_validate(model, X, y, n_folds=5, seed=0)
    assert oof.shape == (len(y),)
    assert set(np.unique(fold_id)) == set(range(5))
    assert ((oof >= 0) & (oof <= 1)).all()
    folds = evaluate.fold_metrics(y, oof, fold_id)
    assert len(folds) == 5
    assert all(set(f) == {"roc_auc", "pr_auc", "brier"} for f in folds)


@pytest.mark.parametrize("name", models.MODEL_NAMES)
def test_every_model_predicts_probabilities(sample, name):
    X, y = sample
    p = models.make_model(name).fit(X, y).predict_proba(X)
    assert p.shape == (len(X), 2)


def test_threshold_metrics():
    m = evaluate.threshold_metrics([1, 1, 0, 0], [0.9, 0.2, 0.8, 0.1], 0.5)
    assert m == {"precision": 0.5, "recall": 0.5, "contacted_share": 0.5}


def test_profit_is_zero_when_nobody_is_contacted():
    assert evaluate.profit([1, 0, 1], [0.5, 0.4, 0.3], 1.01, COSTS) == 0


def test_profit_counts_offers_and_saved_churners():
    # Contact 2: one churner, one not. 0.3 * 900 - 2 * 50 = 170 over 4 customers.
    got = evaluate.profit([1, 0, 1, 0], [0.9, 0.8, 0.1, 0.1], 0.5, COSTS)
    assert got == pytest.approx(170 / 4)


def test_choose_threshold_maximises_profit():
    y = np.array([1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.7, 0.3, 0.2, 0.1, 0.05])
    t = evaluate.choose_threshold(y, p, COSTS)
    curve = evaluate.profit_curve(y, p, COSTS)
    assert evaluate.profit(y, p, t, COSTS) == pytest.approx(curve["profit"].max())


def test_gains_and_capture():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.7, 0.1])
    g = evaluate.gains(y, p)
    assert list(g["churners_caught"]) == [0.5, 0.5, 1.0, 1.0]
    assert evaluate.capture_at(y, p, 0.5) == 0.5
    assert evaluate.capture_at(y, p, 1.0) == 1.0


def test_select_model_prefers_the_simpler_one_within_one_std():
    cv = {
        "simple": {"pr_auc": {"mean": 0.68, "std": 0.04}},
        "complex": {"pr_auc": {"mean": 0.70, "std": 0.04}},
    }
    assert evaluate.select_model(cv, ["simple", "complex"], ["simple", "complex"]) == "simple"
    cv["simple"]["pr_auc"]["mean"] = 0.60
    assert evaluate.select_model(cv, ["simple", "complex"], ["simple", "complex"]) == "complex"


def test_gains_frame_is_monotonic():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    g = evaluate.gains(y, rng.random(200))
    assert isinstance(g, pd.DataFrame)
    assert g["churners_caught"].is_monotonic_increasing
