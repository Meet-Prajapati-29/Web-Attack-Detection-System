"""Feature engineering derived from the notebook's Practical 5."""

from __future__ import annotations

import pandas as pd
from scipy.stats import entropy

try:
    from user_agents import parse
except ImportError:
    parse = None


def is_bot(user_agent: object) -> int:
    """Return 1 when a user-agent is identified as a bot/crawler."""
    if pd.isna(user_agent) or not str(user_agent).strip():
        return 0

    if parse is not None:
        try:
            return int(bool(parse(str(user_agent)).is_bot))
        except Exception:
            pass

    indicators = ("bot", "spider", "crawl", "curl", "wget", "python-requests")
    user_agent_lower = str(user_agent).lower()
    return int(any(indicator in user_agent_lower for indicator in indicators))


def calculate_entropy(text: object) -> float:
    """Calculate character Shannon entropy as implemented in the notebook."""
    if not isinstance(text, str) or not text:
        return 0.0

    frequencies = pd.Series(list(text)).value_counts(normalize=True)
    return float(entropy(frequencies, base=2))


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the five practical features to a cleaned DataFrame."""
    engineered = frame.copy()
    required = {"ip_address", "timestamp", "col1_unknown", "user_agent"}
    missing = required.difference(engineered.columns)
    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(sorted(missing))
        )

    engineered["timestamp"] = pd.to_datetime(
        engineered["timestamp"],
        errors="coerce",
    )

    engineered = engineered.sort_values(
        ["ip_address", "timestamp"],
        kind="stable",
    )

    engineered["ip_request_count"] = (
        engineered["ip_address"].map(
            engineered["ip_address"].value_counts(dropna=False)
        )
    )

    engineered["time_diff"] = (
        engineered
        .groupby("ip_address", dropna=False)["timestamp"]
        .diff()
        .dt.total_seconds()
        .fillna(0)
    )

    if "status_code_freq" not in engineered:
        status_counts = engineered["col1_unknown"].value_counts(
            dropna=False
        )
        engineered["status_code_freq"] = engineered["col1_unknown"].map(
            status_counts
        ).fillna(0)

    engineered["is_bot"] = engineered["user_agent"].apply(is_bot)

    if "referrer_ip" in engineered.columns:
        entropy_source = engineered["referrer_ip"]
    else:
        entropy_source = pd.Series("", index=engineered.index)
    engineered["url_entropy"] = entropy_source.apply(calculate_entropy)

    return engineered
