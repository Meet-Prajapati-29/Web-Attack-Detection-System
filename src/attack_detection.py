"""Rule-based attack labeling derived from the notebook heuristics."""

from __future__ import annotations

import re

import pandas as pd


SQLI_SIGNATURES = [
    r"\bOR\b\s+\d+=\d+",
    r"\bUNION\b.*\bSELECT\b",
    r"--",
    r";",
    r"SLEEP\(",
    r"LOAD_FILE",
    r"DROP\s+TABLE",
]

PATH_TRAVERSAL_SIGNATURES = [
    r"\.\./",
    r"%2e%2e%2f",
    r"\\x2e\\x2e",
    r"/etc/passwd",
    r"\.\.\\",
    r"c:\\windows",
]

XSS_SIGNATURES = [
    r"<script.*?>",
    r"alert\s*\(",
    r"onerror\s*=",
    r"<iframe",
    r"javascript:",
]

BRUTE_FORCE_KEYWORDS = (
    "login",
    "signin",
    "auth",
    "username",
    "password",
)

SQLI_REGEX = "|".join(SQLI_SIGNATURES)
PATH_TRAVERSAL_REGEX = "|".join(PATH_TRAVERSAL_SIGNATURES)
XSS_REGEX = "|".join(XSS_SIGNATURES)


def _matching_mask(
    frame: pd.DataFrame,
    columns: list[str],
    pattern: str,
) -> pd.Series:
    """Create a case-insensitive regex mask across selected columns."""
    mask = pd.Series(False, index=frame.index)
    for column in columns:
        if column not in frame.columns:
            continue
        mask |= frame[column].fillna("").astype(str).str.contains(
            pattern,
            regex=True,
            case=False,
            na=False,
        )
    return mask


def detect_brute_force(
    frame: pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.Series:
    """Identify rows containing brute-force keywords.

    This is a keyword heuristic, not evidence of repeated failed attempts.
    """
    columns = columns or ["col1_unknown", "col2_unknown", "user_agent"]
    keyword_pattern = "|".join(
        re.escape(keyword) for keyword in BRUTE_FORCE_KEYWORDS
    )
    return _matching_mask(frame, columns, keyword_pattern)


def apply_attack_labels(
    frame: pd.DataFrame,
    *,
    target_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Apply notebook-derived labels in the notebook's precedence order."""
    labeled = frame.copy()
    target_columns = target_columns or [
        "col1_unknown",
        "col2_unknown",
        "user_agent",
    ]

    labeled["label"] = "benign"

    labeled.loc[
        _matching_mask(labeled, target_columns, SQLI_REGEX),
        "label",
    ] = "sqli"

    labeled.loc[
        _matching_mask(labeled, target_columns, PATH_TRAVERSAL_REGEX),
        "label",
    ] = "path_traversal"

    labeled.loc[
        _matching_mask(labeled, target_columns, XSS_REGEX),
        "label",
    ] = "xss"

    labeled.loc[
        detect_brute_force(labeled, target_columns),
        "label",
    ] = "brute_force"

    return labeled
