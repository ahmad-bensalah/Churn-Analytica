"""Data quality checks run before modelling, and the cleaning rules.

Each check returns a status:
- pass: the rule holds;
- warn: the rule is broken in a way that is understood and handled;
- fail: the rule is broken and the run stops.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from churn.io import KEY

YES_NO = {"Yes", "No"}
NO_INTERNET = {"Yes", "No", "No internet service"}

ALLOWED_VALUES: dict[str, set] = {
    "Gender": {"Male", "Female"},
    "Senior Citizen": YES_NO,
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "Phone Service": YES_NO,
    "Multiple Lines": {"Yes", "No", "No phone service"},
    "Internet Service": {"DSL", "Fiber optic", "No"},
    "Online Security": NO_INTERNET,
    "Online Backup": NO_INTERNET,
    "Device Protection": NO_INTERNET,
    "Tech Support": NO_INTERNET,
    "Streaming TV": NO_INTERNET,
    "Streaming Movies": NO_INTERNET,
    "Contract": {"Month-to-month", "One year", "Two year"},
    "Paperless Billing": YES_NO,
    "Payment Method": {
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    },
    "Churn Label": YES_NO,
    "Churn Value": {0, 1},
}

# Inclusive bounds. Tenure is capped at 72 months in this dataset. The
# coordinates are a box around California, the only state in the data.
RANGES: dict[str, tuple[float, float]] = {
    "Tenure Months": (0, 72),
    "Monthly Charges": (0, 200),
    "Total Charges": (0, 10_000),
    "Latitude": (32.0, 42.5),
    "Longitude": (-124.5, -114.0),
    "Churn Score": (0, 100),
}

NUMERIC_COLUMNS = ["Tenure Months", "Monthly Charges", "Total Charges", "Latitude", "Longitude"]
INTERNET_SERVICES = [
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
]

# Total Charges should be close to Monthly Charges x Tenure. Prices change
# over time, so a gap is normal; above this relative gap the row is flagged.
TOTAL_TOLERANCE = 0.25


class QualityError(ValueError):
    """Raised when a check fails."""


@dataclass
class Check:
    group: str
    name: str
    status: str  # pass | warn | fail
    detail: str


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the types the CSV files get wrong.

    Total Charges is read as text because 11 rows hold a blank. All 11 are
    customers with a tenure of 0 months: they have not been billed yet, so
    their total is 0, not unknown.
    """
    out = df.copy()
    total = pd.to_numeric(out["Total Charges"].astype(str).str.strip(), errors="coerce")
    new_customer = total.isna() & (out["Tenure Months"] == 0)
    out["Total Charges"] = total.mask(new_customer, 0.0)
    return out


def _status(ok: bool, warn: bool = False) -> str:
    if ok:
        return "pass"
    return "warn" if warn else "fail"


def check_keys(raw: dict[str, pd.DataFrame], merged: pd.DataFrame) -> list[Check]:
    checks = []
    base = set(raw["demographics"][KEY])
    for name in ["demographics", "location", "services", "status"]:
        frame = raw[name]
        dups = int(frame[KEY].duplicated().sum())
        checks.append(
            Check("Keys", f"{KEY} unique in {name}", _status(dups == 0), f"{dups} duplicates")
        )
        if name != "demographics":
            diff = len(base ^ set(frame[KEY]))
            checks.append(
                Check(
                    "Keys",
                    f"Same customers in demographics and {name}",
                    _status(diff == 0),
                    f"{diff} customers in only one file",
                )
            )
    n_in, n_out = len(raw["demographics"]), len(merged)
    lost = len(base - set(merged[KEY]))
    checks.append(
        Check(
            "Keys",
            "No customer lost or duplicated in the merge",
            _status(n_in == n_out and lost == 0 and not merged[KEY].duplicated().any()),
            f"{n_in} customers in, {n_out} rows out, {lost} lost",
        )
    )

    pop = raw["population"]
    per_zip = pop.groupby("Zip Code")["Population"].nunique()
    conflicting = int((per_zip > 1).sum())
    checks.append(
        Check(
            "Keys",
            "One population per zip code",
            _status(conflicting == 0, warn=True),
            f"{conflicting} of {len(per_zip)} zip codes have more than one value "
            f"(up to {int(per_zip.max())}). The median per zip code is joined, "
            "and Population is kept out of the model.",
        )
    )
    unmatched = int(merged["Population"].isna().sum())
    checks.append(
        Check(
            "Keys",
            "Every customer's zip code has a population",
            _status(unmatched == 0),
            f"{unmatched} customers without a match",
        )
    )
    return checks


def check_missing(merged: pd.DataFrame) -> tuple[list[Check], pd.DataFrame]:
    """Missing values per column, counting blank strings as missing."""
    blank = merged.apply(
        lambda s: (
            s.astype(str).str.strip().eq("")
            if pd.api.types.is_string_dtype(s) or s.dtype == object
            else pd.Series(False, index=s.index)
        )
    )
    missing = (merged.isna() | blank).sum()
    table = missing[missing > 0].rename("missing").to_frame()
    checks = []
    for col, n in missing.items():
        if n == 0:
            continue
        if col == "Churn Reason":
            churned = merged["Churn Value"] == 1
            only_stayers = merged.loc[churned, col].notna().all() and (
                merged.loc[~churned, col].isna().all()
            )
            checks.append(
                Check(
                    "Missing values",
                    "Churn Reason empty only for customers who stayed",
                    _status(only_stayers),
                    f"{n} empty; a reason exists only once a customer has left",
                )
            )
        elif col == "Total Charges":
            rows = merged[blank[col] | merged[col].isna()]
            all_new = bool((rows["Tenure Months"] == 0).all())
            checks.append(
                Check(
                    "Missing values",
                    "Total Charges blank only for new customers",
                    _status(all_new, warn=True),
                    f"{n} blanks, all with a tenure of 0 months. Set to 0: nothing billed yet.",
                )
            )
        else:
            checks.append(Check("Missing values", f"{col} complete", "fail", f"{n} missing"))
    if not checks:
        checks.append(Check("Missing values", "All columns complete", "pass", "0 missing"))
    return checks, table


def check_types(df: pd.DataFrame) -> list[Check]:
    checks = []
    for col in NUMERIC_COLUMNS + ["Churn Value"]:
        ok = pd.api.types.is_numeric_dtype(df[col])
        checks.append(Check("Types", f"{col} is numeric", _status(ok), str(df[col].dtype)))
    return checks


def check_allowed_values(df: pd.DataFrame) -> list[Check]:
    checks = []
    for col, allowed in ALLOWED_VALUES.items():
        bad = set(df[col].dropna().unique()) - allowed
        checks.append(
            Check(
                "Allowed values",
                col,
                _status(not bad),
                f"unexpected: {sorted(map(str, bad))}" if bad else f"{len(allowed)} values",
            )
        )
    return checks


def check_ranges(df: pd.DataFrame) -> list[Check]:
    checks = []
    for col, (lo, hi) in RANGES.items():
        out = int(((df[col] < lo) | (df[col] > hi)).sum())
        checks.append(
            Check(
                "Ranges",
                f"{col} in [{lo}, {hi}]",
                _status(out == 0),
                f"{out} outside; observed {df[col].min():g} to {df[col].max():g}",
            )
        )
    return checks


def check_consistency(df: pd.DataFrame) -> list[Check]:
    checks = []
    no_net = df["Internet Service"] == "No"
    bad_net = int((df.loc[no_net, INTERNET_SERVICES] != "No internet service").any(axis=1).sum())
    bad_net += int((df.loc[~no_net, INTERNET_SERVICES] == "No internet service").any(axis=1).sum())
    checks.append(
        Check(
            "Consistency",
            "Internet add-ons match Internet Service",
            _status(bad_net == 0),
            f"{bad_net} rows disagree",
        )
    )
    no_phone = df["Phone Service"] == "No"
    bad_phone = int((no_phone != (df["Multiple Lines"] == "No phone service")).sum())
    checks.append(
        Check(
            "Consistency",
            "Multiple Lines matches Phone Service",
            _status(bad_phone == 0),
            f"{bad_phone} rows disagree",
        )
    )
    billed = df["Tenure Months"] > 0
    expected = df.loc[billed, "Monthly Charges"] * df.loc[billed, "Tenure Months"]
    gap = (df.loc[billed, "Total Charges"] - expected).abs() / expected
    n_far = int((gap > TOTAL_TOLERANCE).sum())
    checks.append(
        Check(
            "Consistency",
            f"Total Charges within {TOTAL_TOLERANCE:.0%} of Monthly x Tenure",
            _status(n_far == 0, warn=True),
            f"{n_far} rows beyond (median gap {gap.median():.1%}). Prices change over a "
            "contract, so some gap is expected; rows are kept.",
        )
    )
    return checks


def outlier_table(df: pd.DataFrame) -> pd.DataFrame:
    """Values outside 1.5 IQR of the quartiles, per numeric column. Reported, not removed."""
    rows = []
    for col in NUMERIC_COLUMNS + ["Population"]:
        s = df[col]
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows.append(
            {
                "column": col,
                "min": s.min(),
                "median": s.median(),
                "max": s.max(),
                "iqr_outliers": int(((s < lo) | (s > hi)).sum()),
            }
        )
    return pd.DataFrame(rows)


def run_checks(raw: dict[str, pd.DataFrame], merged: pd.DataFrame):
    """Run every check on the merged table, before and after cleaning."""
    cleaned = clean(merged)
    checks = check_keys(raw, merged)
    missing_checks, missing_table = check_missing(merged)
    checks += missing_checks
    checks += check_types(cleaned)
    checks += check_allowed_values(cleaned)
    checks += check_ranges(cleaned)
    checks += check_consistency(cleaned)
    return checks, missing_table, outlier_table(cleaned), cleaned


def summary(checks: list[Check]) -> dict:
    counts = {s: sum(c.status == s for c in checks) for s in ["pass", "warn", "fail"]}
    return {**counts, "checks": [asdict(c) for c in checks]}


def raise_on_failure(checks: list[Check]) -> None:
    failed = [c for c in checks if c.status == "fail"]
    if failed:
        lines = "; ".join(f"{c.name}: {c.detail}" for c in failed)
        raise QualityError(f"{len(failed)} quality checks failed: {lines}")


def _md_table(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in frame.iterrows():
        cells = [f"{v:g}" if isinstance(v, float | np.floating) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(
    checks: list[Check], missing: pd.DataFrame, outliers: pd.DataFrame, n: int, path: Path
) -> None:
    s = summary(checks)
    parts = [
        "# Data quality report",
        "",
        "Written by `python -m churn run` before any model is trained. "
        "A failed check stops the run.",
        "",
        f"{n} customers. {s['pass']} checks pass, {s['warn']} warn, {s['fail']} fail.",
        "",
    ]
    for group in dict.fromkeys(c.group for c in checks):
        parts += [f"## {group}", ""]
        frame = pd.DataFrame(
            [
                {"check": c.name, "status": c.status, "detail": c.detail}
                for c in checks
                if c.group == group
            ]
        )
        parts += [_md_table(frame), ""]
        if group == "Missing values" and len(missing):
            parts += [
                "Missing or blank values per column, in the raw merged table:",
                "",
                _md_table(missing.reset_index(names="column")),
                "",
            ]
    parts += [
        "## Outliers",
        "",
        "Values beyond 1.5 times the interquartile range. They are reported and kept: "
        "all are valid customers, and the models used are not thrown off by them.",
        "",
        _md_table(outliers),
        "",
    ]
    path.write_text("\n".join(parts))
