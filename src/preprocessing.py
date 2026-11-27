"""Clean and preprocess parsed log records."""

from __future__ import annotations

import ipaddress
from typing import Iterable

import pandas as pd


def coerce_invalid_string(value: object) -> pd.NA | str:
    """Return a cleaned string, or missing for blank/numeric-only values."""
    if pd.isna(value):
        return pd.NA

    cleaned = str(value).strip()
    if not cleaned or cleaned.isdigit():
        return pd.NA
    return cleaned


def ipv4_to_numeric(ip_value: object) -> int | None:
    """Convert an IPv4 address to an integer, returning None when invalid."""
    if not isinstance(ip_value, str):
        return None

    try:
        return int(ipaddress.IPv4Address(ip_value.strip()))
    except (ipaddress.AddressValueError, AttributeError):
        return None


def is_ipv4_private(ip_value: object) -> bool:
    """Return whether an IPv4 address belongs to an RFC1918 private range."""
    if not isinstance(ip_value, str):
        return False

    try:
        address = ipaddress.IPv4Address(ip_value.strip())
    except ipaddress.AddressValueError:
        return False

    return any(
        address in network
        for network in (
            ipaddress.IPv4Network("10.0.0.0/8"),
            ipaddress.IPv4Network("172.16.0.0/12"),
            ipaddress.IPv4Network("192.168.0.0/16"),
        )
    )


def preprocess_logs(
    frame: pd.DataFrame,
    *,
    columns_to_clean: Iterable[str] = ("user_agent",),
) -> pd.DataFrame:
    """Clean timestamps, ports, strings, and IPv4 address representations."""
    cleaned = frame.copy()
    required_columns = {"timestamp", "port", "ip_address", "user_agent"}
    missing = required_columns.difference(cleaned.columns)
    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(sorted(missing))
        )

    cleaned["timestamp"] = pd.to_datetime(
        cleaned["timestamp"],
        errors="coerce",
    )
    cleaned["port"] = pd.to_numeric(cleaned["port"], errors="coerce")

    for column in columns_to_clean:
        if column not in cleaned.columns:
            continue
        cleaned[column] = (
            cleaned[column]
            .astype("string")
            .apply(coerce_invalid_string)
            .astype("string")
        )

    cleaned["ip_address_numeric"] = cleaned["ip_address"].apply(
        ipv4_to_numeric
    )

    return cleaned
