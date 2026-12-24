import numpy as np
import pandas as pd

from churn import errors, features, segments


def test_segments_choose_k_by_silhouette(clean):
    df = features.add_features(clean.sample(1500, random_state=0))
    seg = segments.fit_segments(df, (2, 4), seed=0)
    assert seg.k == max(seg.silhouette, key=seg.silhouette.get)
    assert set(seg.silhouette) == {2, 3, 4}
    labels = seg.predict(df)
    assert len(labels) == len(df) and set(labels) <= set(range(seg.k))


def test_segment_profiles_have_a_description_and_action(clean):
    df = features.add_features(clean.sample(1500, random_state=0))
    seg = segments.fit_segments(df, (2, 4), seed=0)
    prof = segments.profile(df, seg.kmeans.labels_, df[features.TARGET])
    assert len(prof) == seg.k
    assert prof["customers"].sum() == len(df)
    assert prof["description"].str.len().gt(0).all()
    assert prof["action"].str.len().gt(0).all()
    assert prof["churn_rate"].between(0, 1).all()


def test_false_negatives_by_group():
    frame = pd.DataFrame(
        {
            "group": ["a", "a", "a", "b", "b"],
            "churn": [1, 1, 0, 1, 0],
            "proba": [0.9, 0.1, 0.2, 0.05, 0.6],
        }
    )
    tables = errors.analyse(frame, 0.5, ["group"])
    t = tables["group"]
    assert t.loc["a", "churners"] == 2 and t.loc["a", "missed"] == 1
    assert t.loc["b", "missed"] == 1 and t.loc["b", "miss_rate"] == 1.0
    assert np.isclose(t["share_of_misses"].sum(), 1.0)


def test_tenure_bands_cover_the_range():
    bands = errors.tenure_band(pd.Series([0, 12, 13, 48, 72]))
    assert list(bands) == ["0-12", "0-12", "13-24", "25-48", "49-72"]
