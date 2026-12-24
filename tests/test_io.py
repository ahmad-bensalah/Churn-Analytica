import pytest

from churn import io


def test_merge_keeps_every_customer_once(raw, merged):
    assert len(merged) == len(raw["demographics"]) == 7043
    assert merged[io.KEY].is_unique
    assert set(merged[io.KEY]) == set(raw["demographics"][io.KEY])


def test_merge_has_columns_from_every_file(merged):
    for col in ["Gender", "City", "Contract", "Churn Value", "Population"]:
        assert col in merged.columns


def test_population_is_one_value_per_zip(raw):
    pop = io.population_by_zip(raw["population"])
    assert pop["Zip Code"].is_unique
    some_zip = raw["population"]["Zip Code"].iloc[0]
    expected = raw["population"].loc[raw["population"]["Zip Code"] == some_zip, "Population"]
    assert pop.set_index("Zip Code").loc[some_zip, "Population"] == expected.median()


def test_every_customer_gets_a_population(merged):
    assert merged["Population"].notna().all()


def test_missing_customer_in_one_file_is_refused(raw_copy):
    raw_copy["services"] = raw_copy["services"].iloc[1:]
    with pytest.raises(io.MergeError):
        io.merge(raw_copy)


def test_duplicate_key_is_refused(raw_copy):
    s = raw_copy["status"]
    raw_copy["status"] = s.iloc[list(range(len(s))) + [0]]
    with pytest.raises(io.MergeError):
        io.merge(raw_copy)


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        io.load_raw(tmp_path)
