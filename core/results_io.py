"""Small, exclusive CSV and JSON writers shared by analyses and experiments."""

import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path


def write_csv(
    path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, object]]
) -> None:
    """Write a new CSV, representing unavailable values as NA."""
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: "NA" if row.get(key) is None else row[key] for key in fields}
            )


def write_json(path: Path, value: object) -> None:
    """Write valid JSON with nulls; refuse NaN, infinity, and collisions."""
    encoded = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
