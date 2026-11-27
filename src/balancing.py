"""Train/test splitting and training-data balancing."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.model_selection import train_test_split


DEFAULT_FEATURES = [
    "ip_request_count",
    "time_diff",
    "status_code_freq",
    "is_bot",
    "url_entropy",
    "ip_address_numeric",
]


def split_and_balance(
    frame: pd.DataFrame,
    *,
    features: list[str] | None = None,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.DataFrame,
    pd.Series,
]:
    """Split first, then undersample and oversample training data only."""
    features = features or [
        column
        for column in DEFAULT_FEATURES
        if column in frame.columns
    ]
    if not features:
        raise ValueError("No feature columns are available for balancing.")

    X = frame[features].apply(pd.to_numeric, errors="coerce")
    y = frame["label"].astype(str)

    if X.isna().any().any():
        X = X.fillna(0)

    class_counts = y.value_counts()
    stratify = y if len(class_counts) >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    if len(class_counts) < 2:
        return (
            X_train,
            X_test,
            y_train,
            y_test,
            X_train.copy(),
            y_train.copy(),
        )

    X_train_bal = X_train
    y_train_bal = y_train

    try:
        under_sampler = RandomUnderSampler(random_state=random_state)
        X_train_bal, y_train_bal = under_sampler.fit_resample(
            X_train_bal,
            y_train_bal,
        )
    except Exception as error:
        warnings.warn(
            f"RandomUnderSampler failed: {error}. "
            "Proceeding without undersampling.",
        )

    try:
        smote = SMOTE(random_state=random_state)
        X_train_bal, y_train_bal = smote.fit_resample(
            X_train_bal,
            y_train_bal,
        )
    except Exception as error:
        warnings.warn(
            f"SMOTE failed: {error}. Falling back to RandomOverSampler.",
        )
        over_sampler = RandomOverSampler(random_state=random_state)
        X_train_bal, y_train_bal = over_sampler.fit_resample(
            X_train_bal,
            y_train_bal,
        )

    X_train_bal = pd.DataFrame(X_train_bal, columns=features)
    y_train_bal = pd.Series(
        y_train_bal,
        name="label",
    )

    return X_train, X_test, y_train, y_test, X_train_bal, y_train_bal
