"""Record-level document preparation and chunk metadata."""
from __future__ import annotations

from typing import Any

import pandas as pd


def build_documents(frame: pd.DataFrame) -> list[dict[str, Any]]:
    documents: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        record_id = str(row["id"])
        category = str(row["category"])
        question = str(row["question"])
        answer = str(row["answer"])
        text = (
            f"Category: {category}\n"
            f"Question: {question}\n"
            f"Answer: {answer}\n"
            f"Source ID: {record_id}"
        )
        documents.append(
            {
                "record_id": record_id,
                "chunk_id": f"{record_id}_C1",
                "category": category,
                "question": question,
                "answer": answer,
                "source": str(row["source"]),
                "source_url": str(row.get("source_url", "")),
                "text": text,
            }
        )
    return documents
