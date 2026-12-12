"""Run reproducible retrieval-only benchmark without a live LLM."""
from __future__ import annotations

import pandas as pd
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.app_state import initialize_default_store
from src.hybrid_search import keyword_retrieve, reciprocal_rank_fusion
from src.retriever import semantic_retrieve


def metrics(rows: pd.DataFrame, result_map: dict[str, list[str]]) -> dict[str, float]:
    hit1 = hit3 = hit5 = mrr = 0
    for _, row in rows.iterrows():
        expected = str(row["expected_source_ids"]).strip()
        if not expected:
            continue
        ids = result_map[row["test_id"]]
        hit1 += expected in ids[:1]
        hit3 += expected in ids[:3]
        hit5 += expected in ids[:5]
        mrr += next(
            (1.0 / (rank + 1) for rank, record_id in enumerate(ids) if record_id == expected),
            0.0,
        )
    eligible = len(rows)
    return {
        "hit_rate_at_1": hit1 / eligible,
        "hit_rate_at_3": hit3 / eligible,
        "hit_rate_at_5": hit5 / eligible,
        "mean_reciprocal_rank": mrr / eligible,
        "eligible_questions": eligible,
    }


def main() -> None:
    store = initialize_default_store.__wrapped__()
    tests = pd.read_csv("data/evaluation_questions.csv")
    answerable = tests[
        tests["question_type"].isin(["direct_factual", "paraphrased"])
        & tests["expected_source_ids"].notna()
        & tests["expected_source_ids"].astype(str).str.strip().ne("")
    ].copy()

    for method in ("semantic", "keyword", "hybrid"):
        result_map: dict[str, list[str]] = {}
        for _, row in answerable.iterrows():
            if method == "semantic":
                results, _ = semantic_retrieve(
                    store["index"], store["documents"], str(row["question"]), 5
                )
            elif method == "keyword":
                results = keyword_retrieve(store["documents"], str(row["question"]), 5)
            else:
                semantic, _ = semantic_retrieve(
                    store["index"], store["documents"], str(row["question"]), 20
                )
                keyword = keyword_retrieve(store["documents"], str(row["question"]), 20)
                results = reciprocal_rank_fusion([semantic, keyword])[:5]
            result_map[row["test_id"]] = [record["record_id"] for record in results]

        print(method, metrics(answerable, result_map))
        for _, row in answerable.iterrows():
            ids = result_map[row["test_id"]]
            if str(row["expected_source_ids"]) not in ids:
                print(
                    "FAIL",
                    row["test_id"],
                    row["question"],
                    "expected",
                    row["expected_source_ids"],
                    "retrieved",
                    ids,
                )


if __name__ == "__main__":
    main()
