"""Command line: `python -m churn run`."""

from __future__ import annotations

import argparse
import logging

from churn.pipeline import run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="churn", description="Churn analysis pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="Run the whole pipeline and write reports/")
    p_run.add_argument("--data-dir", default="data")
    p_run.add_argument("--config", default="config.yaml")
    p_run.add_argument("--reports", default="reports")
    p_run.add_argument("--artifacts", default="artifacts")
    p_tab = sub.add_parser("tables", help="Print the README results tables")
    p_tab.add_argument("--reports", default="reports")
    args = parser.parse_args(argv)

    if args.command == "tables":
        import json
        from pathlib import Path

        from churn.report import tables

        print(tables(json.loads((Path(args.reports) / "metrics.json").read_text())))
        return 0

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if args.command == "run":
        run(args.data_dir, args.config, args.reports, args.artifacts)
    return 0
