"""Load and parse the JSON-array log format used by this project."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


COLUMN_NAMES = [
    "col1_unknown",
    "col2_unknown",
    "timestamp",
    "ip_address",
    "port",
    "user_agent",
    "language",
    "referrer_ip",
]

RECORD_LENGTH = len(COLUMN_NAMES)


def iter_json_arrays(text: str) -> tuple[list[list], int]:
    """Decode one or more adjacent JSON arrays from a text line.

    Returns decoded arrays and the number of unrecoverable JSON decoding
    failures found in the line.
    """
    decoder = json.JSONDecoder()
    position = 0
    malformed_segments = 0
    arrays: list[list] = []

    while position < len(text):
        while position < len(text) and text[position].isspace():
            position += 1
        if position >= len(text):
            break

        try:
            value, end = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            malformed_segments += 1
            break

        if isinstance(value, list):
            arrays.append(value)
        position = end

    return arrays, malformed_segments


def parse_log_line(line: str) -> tuple[list[list], int]:
    """Parse one line containing a JSON array or adjacent JSON arrays."""
    if not line or not line.strip():
        return [], 0

    text = line.strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        arrays, malformed_segments = iter_json_arrays(text)
        return arrays, malformed_segments

    if isinstance(value, list):
        return [value], 0
    return [], 1


def load_logs(
    log_file_path: str | Path,
    *,
    progress_interval: int = 50000,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load JSON-array records from a log file into a positional DataFrame."""
    path = Path(log_file_path).expanduser()
    records: list[list] = []
    total_lines = 0
    empty_lines = 0
    malformed_lines = 0
    invalid_record_shapes = 0
    recovered_arrays = 0

    with path.open("r", encoding="utf-8", errors="replace") as log_file:
        for line_number, line in enumerate(log_file, start=1):
            total_lines += 1

            if not line.strip():
                empty_lines += 1
                continue

            parsed_arrays, malformed_segments = parse_log_line(line)
            if malformed_segments:
                malformed_lines += 1

            for record in parsed_arrays:
                if len(record) != RECORD_LENGTH:
                    invalid_record_shapes += 1
                    continue
                records.append(record)

            if len(parsed_arrays) > 1:
                recovered_arrays += len(parsed_arrays) - 1

            if progress_interval > 0 and line_number % progress_interval == 0:
                print(
                    f"Processed {line_number:,} lines; "
                    f"valid records: {len(records):,}"
                )

    frame = pd.DataFrame(records, columns=COLUMN_NAMES)

    stats = {
        "total_lines": total_lines,
        "empty_lines": empty_lines,
        "malformed_lines": malformed_lines,
        "invalid_record_shapes": invalid_record_shapes,
        "recovered_arrays": recovered_arrays,
        "valid_records": len(frame),
    }
    return frame, stats


def print_load_summary(stats: dict[str, int]) -> None:
    """Print a concise summary of log loading statistics."""
    print(f"Valid records: {stats['valid_records']:,}")
    print(f"Malformed lines: {stats['malformed_lines']:,}")
    print(f"Concatenated arrays recovered: {stats['recovered_arrays']:,}")
    print(f"Invalid record shapes: {stats['invalid_record_shapes']:,}")
    print(f"Empty lines: {stats['empty_lines']:,}")
