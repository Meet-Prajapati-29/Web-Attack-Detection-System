"""Evaluate trained attack-detection models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


def evaluate_models(
    trained_models: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Generate predictions and per-model evaluation artifacts."""
    summary_rows: list[dict[str, float | str]] = []
    details: dict[str, dict[str, Any]] = {}

    for name, model in trained_models.items():
        predictions = model.predict(X_test)

        accuracy = float(accuracy_score(y_test, predictions))
        matrix = confusion_matrix(y_test, predictions)
        report_text = classification_report(
            y_test,
            predictions,
            zero_division=0,
        )
        report = classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0,
        )

        summary_rows.append(
            {
                "model": name,
                "accuracy": accuracy,
            }
        )
        details[name] = {
            "predictions": predictions,
            "accuracy": accuracy,
            "confusion_matrix": matrix,
            "classification_report": report,
            "classification_report_text": report_text,
        }

    summary = pd.DataFrame(summary_rows).sort_values(
        "accuracy",
        ascending=False,
        ignore_index=True,
    )
    return summary, details


def save_evaluation_report(
    summary: pd.DataFrame,
    details: dict[str, dict[str, Any]],
    output_directory: str | Path,
) -> Path:
    """Save a human-readable model comparison report."""
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    report_path = directory / "model_evaluation.txt"

    lines = ["Model Accuracy Summary", "======================"]
    lines.append(summary.to_string(index=False))

    for name, result in details.items():
        lines.extend(
            [
                "",
                f"Model: {name}",
                f"Accuracy: {result['accuracy']:.4f}",
                "Confusion Matrix:",
                str(result["confusion_matrix"]),
                "Classification Report:",
                result["classification_report_text"],
            ]
        )

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
