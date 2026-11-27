"""Train and compare notebook-selected machine-learning models."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_models(random_state: int = 42) -> dict[str, Any]:
    """Build the three models used in the notebook."""
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
            n_jobs=-1,
        ),
        "SVM": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    SVC(
                        kernel="rbf",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    models: dict[str, Any] | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit each model on the balanced training partition."""
    models = models or build_models(random_state=random_state)

    trained: dict[str, Any] = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained[name] = model
    return trained


def save_models(
    trained_models: dict[str, Any],
    output_directory: str | Path,
) -> dict[str, Path]:
    """Serialize trained models and return their file paths."""
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)

    saved: dict[str, Path] = {}
    for name, model in trained_models.items():
        path = directory / f"{name.lower()}_model.pkl"
        with path.open("wb") as model_file:
            pickle.dump(model, model_file)
        saved[name] = path
    return saved
