"""Data aggregation and visualization derived from notebook Practicals 7 and 8."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .preprocessing import is_ipv4_private


ATTACK_LABELS = ("sqli", "xss", "path_traversal", "brute_force")


def build_ip_attack_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Build IP-versus-label counts."""
    return (
        frame.groupby(["ip_address", "label"], dropna=False)
        .size()
        .unstack(fill_value=0)
    )


def build_hourly_traffic(frame: pd.DataFrame) -> pd.DataFrame:
    """Build hourly total traffic and SQLi counts."""
    traffic = frame.copy()
    traffic["timestamp"] = pd.to_datetime(
        traffic["timestamp"],
        errors="coerce",
    )
    traffic = traffic.dropna(subset=["timestamp"]).set_index("timestamp")

    hourly_total = traffic.resample("h").size()
    hourly_sqli = (
        traffic[traffic["label"] == "sqli"]
        .resample("h")
        .size()
    )

    return pd.DataFrame(
        {
            "total_requests": hourly_total,
            "sqli_attacks": hourly_sqli.reindex(hourly_total.index, fill_value=0),
        },
        index=hourly_total.index,
    ).rename_axis("timestamp").reset_index()


def filter_analysis_data(
    frame: pd.DataFrame,
    *,
    remove_bots: bool = True,
    remove_private_ips: bool = True,
) -> pd.DataFrame:
    """Remove bots and RFC1918 addresses for external-threat analysis."""
    filtered = frame.copy()

    if remove_bots and "is_bot" in filtered.columns:
        filtered = filtered[
            filtered["is_bot"].fillna(0).astype(int) == 0
        ]

    if remove_private_ips and "ip_address" in filtered.columns:
        private_mask = filtered["ip_address"].apply(is_ipv4_private)
        filtered = filtered.loc[~private_mask]

    return filtered


def create_visualizations(
    frame: pd.DataFrame,
    output_directory: str | Path,
) -> list[Path]:
    """Create Practical 7/8 static charts and save them as PNG files."""
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    traffic = build_hourly_traffic(frame)
    if not traffic.empty:
        fig, axis = plt.subplots(figsize=(12, 5))
        sns.lineplot(
            data=traffic,
            x="timestamp",
            y="total_requests",
            ax=axis,
            color="dodgerblue",
        )
        axis.set_title("Hourly Traffic Volume")
        axis.set_xlabel("Timestamp")
        axis.set_ylabel("Request Count")
        fig.tight_layout()
        path = directory / "hourly_traffic.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(path)

        fig, axis = plt.subplots(figsize=(12, 5))
        sns.lineplot(
            data=traffic,
            x="timestamp",
            y="sqli_attacks",
            ax=axis,
            color="firebrick",
        )
        axis.set_title("SQL Injection Activity Over Time")
        axis.set_xlabel("Timestamp")
        axis.set_ylabel("SQLi Count")
        fig.tight_layout()
        path = directory / "hourly_sqli_activity.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(path)

    ip_matrix = build_ip_attack_matrix(frame)
    existing_attack_columns = [
        column for column in ATTACK_LABELS if column in ip_matrix.columns
    ]
    if existing_attack_columns:
        top_ips = (
            ip_matrix[existing_attack_columns]
            .sum(axis=1)
            .nlargest(10)
        )
        fig, axis = plt.subplots(figsize=(12, 6))
        sns.barplot(
            x=top_ips.values,
            y=top_ips.index,
            ax=axis,
            palette="Reds_r",
            hue=top_ips.index,
            legend=False,
        )
        axis.set_title("Top 10 Attacking IPs")
        axis.set_xlabel("Attack Count")
        axis.set_ylabel("IP Address")
        fig.tight_layout()
        path = directory / "top_attacking_ips.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(path)

    if "col1_unknown" in frame.columns:
        top_values = frame["col1_unknown"].astype(str).value_counts().nlargest(10)
        fig, axis = plt.subplots(figsize=(10, 6))
        sns.barplot(
            x=top_values.index,
            y=top_values.values,
            ax=axis,
            palette="mako",
            hue=top_values.index,
            legend=False,
        )
        axis.set_title("Top col1_unknown Frequencies")
        axis.set_xlabel("col1_unknown")
        axis.set_ylabel("Count")
        fig.tight_layout()
        path = directory / "top_col1_unknown_values.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(path)

    if "ip_address" in frame.columns and "col1_unknown" in frame.columns:
        crosstab = pd.crosstab(
            frame["ip_address"],
            frame["col1_unknown"].astype(str),
        )
        top_ips = crosstab.sum(axis=1).nlargest(10).index
        top_values = crosstab.sum(axis=0).nlargest(10).index
        heatmap_data = crosstab.loc[top_ips, top_values]

        fig, axis = plt.subplots(figsize=(14, 8))
        sns.heatmap(
            heatmap_data,
            annot=True,
            fmt="d",
            cmap="YlGnBu",
            linewidths=0.5,
            ax=axis,
        )
        axis.set_title("Top IPs vs Top col1_unknown Values")
        fig.tight_layout()
        path = directory / "ip_request_heatmap.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(path)

    return saved
