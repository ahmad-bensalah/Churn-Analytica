import pytest

from churn import io, quality


def test_blank_total_charges_become_zero_for_new_customers(merged, clean):
    blank = merged["Total Charges"].astype(str).str.strip() == ""
    assert blank.sum() == 11
    assert (merged.loc[blank, "Tenure Months"] == 0).all()
    assert (clean.loc[blank, "Total Charges"] == 0).all()
    assert clean["Total Charges"].notna().all()


def test_real_data_passes_every_check(raw, merged):
    checks, _, _, _ = quality.run_checks(raw, merged)
    failed = [c for c in checks if c.status == "fail"]
    assert failed == []
    quality.raise_on_failure(checks)


def test_population_conflict_is_a_warning(raw, merged):
    checks, _, _, _ = quality.run_checks(raw, merged)
    pop = [c for c in checks if c.name == "One population per zip code"][0]
    assert pop.status == "warn"


def _statuses(raw, merged):
    checks, _, _, _ = quality.run_checks(raw, merged)
    return {c.name: c.status for c in checks}


def test_unknown_category_fails(raw, merged):
    bad = merged.copy()
    bad.loc[bad.index[0], "Contract"] = "Weekly"
    assert _statuses(raw, bad)["Contract"] == "fail"


def test_tenure_out_of_range_fails(raw, merged):
    bad = merged.copy()
    bad.loc[bad.index[0], "Tenure Months"] = 500
    assert _statuses(raw, bad)["Tenure Months in [0, 72]"] == "fail"


def test_inconsistent_internet_add_on_fails(raw, merged):
    bad = merged.copy()
    i = bad.index[bad["Internet Service"] == "No"][0]
    bad.loc[i, "Online Security"] = "Yes"
    assert _statuses(raw, bad)["Internet add-ons match Internet Service"] == "fail"


def test_unexplained_missing_value_fails(raw, merged):
    bad = merged.copy()
    bad.loc[bad.index[0], "Gender"] = None
    with pytest.raises(quality.QualityError):
        checks, _, _, _ = quality.run_checks(raw, bad)
        quality.raise_on_failure(checks)


def test_duplicate_key_fails(raw_copy, merged):
    d = raw_copy["location"]
    raw_copy["location"] = d.iloc[list(range(len(d))) + [0]]
    statuses = _statuses(raw_copy, merged)
    assert statuses[f"{io.KEY} unique in location"] == "fail"


def test_report_is_written(raw, merged, tmp_path):
    checks, missing, outliers, df = quality.run_checks(raw, merged)
    path = tmp_path / "quality.md"
    quality.write_report(checks, missing, outliers, len(df), path)
    text = path.read_text()
    assert "Total Charges blank only for new customers" in text
    assert "0 fail" in text
