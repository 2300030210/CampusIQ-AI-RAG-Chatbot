"""Data cleaning and dataset quality reporting."""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

TAG_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")


def clean_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value)
    text = TAG_RE.sub(" ", text)
    text = text.replace("\u00a0", " ")
    return SPACE_RE.sub(" ", text).strip()


def clean_dataset(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    original_count = len(frame)
    missing_values = int(frame.isna().sum().sum())
    working = frame.copy()
    for column in ["id", "category", "question", "answer", "source", "source_url"]:
        if column in working.columns:
            working[column] = working[column].map(clean_text)
    duplicate_count = int(working.duplicated(subset=["question", "answer"]).sum())
    working = working.drop_duplicates(subset=["question", "answer"], keep="first")
    working = working[
        working["id"].ne("")
        & working["category"].ne("")
        & working["question"].ne("")
        & working["answer"].ne("")
        & working["source"].ne("")
    ].copy()
    working = working.drop_duplicates(subset=["id"], keep="first")
    working["id"] = working["id"].str.upper()
    if "source_url" not in working:
        working["source_url"] = ""

    conflicts = 0
    if len(working):
        normalized_question = working["question"].str.casefold()
        conflict_groups = working.groupby(normalized_question)["answer"].nunique()
        conflicts = int((conflict_groups > 1).sum())
        working = working.drop_duplicates(subset=["question"], keep="first")

    cleaned_count = len(working)
    category_counts = working["category"].value_counts().sort_values(ascending=False)
    summary = {
        "original_count": original_count,
        "cleaned_count": cleaned_count,
        "missing_values": missing_values,
        "duplicate_records_removed": duplicate_count,
        "invalid_records": max(original_count - cleaned_count - duplicate_count, 0),
        "category_count": int(working["category"].nunique()),
        "category_distribution": category_counts.to_dict(),
        "conflicting_answers": conflicts,
    }
    return working.reset_index(drop=True), summary
