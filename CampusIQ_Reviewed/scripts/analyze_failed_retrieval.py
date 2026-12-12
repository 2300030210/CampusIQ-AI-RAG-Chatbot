"""Print the top 20 semantic candidates for failed answerable evaluation questions."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.app_state import initialize_default_store
from src.retriever import semantic_retrieve


def main() -> None:
    store = initialize_default_store.__wrapped__()
    tests = pd.read_csv("data/evaluation_questions.csv")
    answerable = tests[
        tests["question_type"].isin(["direct_factual", "paraphrased"])
        & tests["expected_source_ids"].notna()
    ]
    for _, row in answerable.iterrows():
        results, _ = semantic_retrieve(
            store["index"], store["documents"], str(row["question"]), 20
        )
        ids = [item["record_id"] for item in results]
        expected = str(row["expected_source_ids"])
        if expected not in ids[:5]:
            print(
                row["test_id"],
                row["question"],
                "expected", expected,
                "top20", [(item["record_id"], round(item["score"], 3)) for item in results[:20]],
            )


if __name__ == "__main__":
    main()
