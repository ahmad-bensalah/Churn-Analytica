import pytest

from churn import features


@pytest.mark.parametrize("col", sorted(features.LEAKY_COLUMNS))
def test_guard_refuses_each_leaky_column(col):
    with pytest.raises(features.LeakageError):
        features.assert_no_leakage(["Tenure Months", col])


def test_guard_refuses_the_target():
    with pytest.raises(features.LeakageError):
        features.assert_no_leakage(["Tenure Months", features.TARGET])


def test_guard_accepts_the_feature_list():
    features.assert_no_leakage(features.FEATURES)


def test_known_leaks_are_listed():
    expected = {
        "Churn Label",
        "Churn Reason",
        "Churn Score",
        "Churn Score Category",
        "CLTV",
        "CLTV Category",
    }
    assert expected <= set(features.LEAKY_COLUMNS)
    assert all(features.LEAKY_COLUMNS[c].strip() for c in expected)


def test_split_xy_has_no_leaky_column(clean):
    X, y = features.split_xy(clean)
    assert list(X.columns) == features.FEATURES
    assert not set(X.columns) & set(features.LEAKY_COLUMNS)
    assert len(X) == len(y) == len(clean)
    assert set(y.unique()) == {0, 1}


def test_n_services_counts_optional_services(clean):
    df = features.add_features(clean)
    assert df["N Services"].between(0, len(features.OPTIONAL_SERVICES)).all()
    row = df.iloc[0]
    assert row["N Services"] == sum(row[c] == "Yes" for c in features.OPTIONAL_SERVICES)


def test_preprocessor_output_has_no_missing_values(clean):
    X, _ = features.split_xy(clean)
    Z = features.make_preprocessor().fit_transform(X)
    assert Z.shape[0] == len(X)
    assert not (Z != Z).any()
