"""Small validation helpers."""
from __future__ import annotations


def validate_query(query: str) -> str:
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Enter a question.")
    if len(cleaned) > 1000:
        raise ValueError("Question must be 1000 characters or fewer.")
    return cleaned
