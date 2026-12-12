"""CSV and JSON dataset loading utilities."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {"id", "category", "question", "answer", "source", "source_url"}


def load_csv(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"id": "string"})
    validate_schema(frame)
    return frame


def load_json(path: str | Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    frame = pd.DataFrame(payload if isinstance(payload, list) else payload["records"])
    validate_schema(frame)
    return frame


def validate_schema(frame: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
