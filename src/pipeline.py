"""End-to-end pipeline for the modular log-analysis project."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .attack_detection import apply_attack_labels
from .balancing import split_and_balance
from .evaluate import evaluate_models, save_evaluation_report
from .feature_engineering import engineer_features
from .load_logs import load_logs, print_load_summary
from .preprocessing import preprocess_logs
from .train_model import save_models, train_models
from .visualization import create_visualizations


class LogDataPipeline:
    """Run loading, preprocessing, labeling, features, training, and exports."""

    def __init__(
        self,
        log_file_path: str | Path,
        *,
        processed_directory: str | Path = "data/processed",
        models_directory: str | Path = "models",
        reports_directory: str | Path = "reports",
    ) -> None:
        self.log_file_path = Path(log_file_path)
        self.processed_directory = Path(processed_directory)
        self.models_directory = Path(models_directory)
        self.reports_directory = Path(reports_directory)

        self.df: pd.DataFrame | None = None
        self.X_train: pd.DataFrame | None = None
        self.X_test: pd.DataFrame | None = None
        self.y_train: pd.Series | None = None
        self.y_test: pd.Series | None = None
        self.X_train_bal: pd.DataFrame | None = None
        self.y_train_bal: pd.Series | None = None

    def run(
        self,
        *,
        generate_visualizations: bool = True,
        train_machine_learning: bool = True,
        progress_interval: int = 50000,
    ) -> pd.DataFrame:
        """Execute the complete notebook-derived processing workflow."""
        print("Loading logs...")
        frame, load_stats = load_logs(
            self.log_file_path,
            progress_interval=progress_interval,
        )
        print_load_summary(load_stats)

        print("Preprocessing...")
        frame = preprocess_logs(frame)

        print("Applying attack labels...")
        frame = apply_attack_labels(frame)

        print("Engineering features...")
        frame = engineer_features(frame)
        self.df = frame

        self.processed_directory.mkdir(parents=True, exist_ok=True)
        processed_path = self.processed_directory / "processed_logs.csv"
        frame.to_csv(processed_path, index=False)
        print(f"Processed data saved: {processed_path}")

        if generate_visualizations:
            print("Creating visualizations...")
            chart_paths = create_visualizations(
                frame,
                self.reports_directory,
            )
            print(f"Created {len(chart_paths)} visualizations.")

        if train_machine_learning:
            print("Splitting and balancing data...")
            (
                self.X_train,
                self.X_test,
                self.y_train,
                self.y_test,
                self.X_train_bal,
                self.y_train_bal,
            ) = split_and_balance(frame)

            print("Training models...")
            trained_models = train_models(
                self.X_train_bal,
                self.y_train_bal,
            )
            saved_models = save_models(
                trained_models,
                self.models_directory,
            )
            print(f"Saved {len(saved_models)} models.")

            print("Evaluating models...")
            summary, details = evaluate_models(
                trained_models,
                self.X_test,
                self.y_test,
            )
            report_path = save_evaluation_report(
                summary,
                details,
                self.reports_directory,
            )
            print(summary.to_string(index=False))
            print(f"Evaluation report saved: {report_path}")

        return frame
