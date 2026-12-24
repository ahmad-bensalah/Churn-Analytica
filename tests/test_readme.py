"""The README results tables match reports/metrics.json exactly."""

import json

from churn import report
from tests.conftest import ROOT


def test_readme_tables_match_metrics():
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    readme = (ROOT / "README.md").read_text()
    assert report.cv_table(metrics) in readme
    assert report.test_table(metrics) in readme
