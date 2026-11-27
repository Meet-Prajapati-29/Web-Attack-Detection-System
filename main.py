"""Command-line entry point for the log-analysis pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.pipeline import LogDataPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Web Attack Detection log-analysis pipeline.",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=Path("cj.log"),
        help="Path to the line-delimited JSON-array log file.",
    )
    parser.add_argument(
        "--processed",
        type=Path,
        default=Path("data/processed"),
        help="Directory for processed CSV output.",
    )
    parser.add_argument(
        "--models",
        type=Path,
        default=Path("models"),
        help="Directory for serialized model files.",
    )
    parser.add_argument(
        "--reports",
        type=Path,
        default=Path("reports"),
        help="Directory for charts and evaluation reports.",
    )
    parser.add_argument(
        "--skip-visualizations",
        action="store_true",
        help="Do not create chart image files.",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Do not split, balance, train, or evaluate models.",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=50000,
        help="Lines between progress messages; use 0 to disable.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    pipeline = LogDataPipeline(
        args.log,
        processed_directory=args.processed,
        models_directory=args.models,
        reports_directory=args.reports,
    )
    pipeline.run(
        generate_visualizations=not args.skip_visualizations,
        train_machine_learning=not args.skip_training,
        progress_interval=args.progress_interval,
    )


if __name__ == "__main__":
    main()
