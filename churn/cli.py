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
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if args.command == "run":
        run(args.data_dir, args.config, args.reports, args.artifacts)
    return 0
