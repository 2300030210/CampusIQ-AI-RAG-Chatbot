"""Optional cross-encoder reranking benchmark."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.app_state import initialize_default_store
from src.retriever import semantic_retrieve


def main() -> None:
    from sentence_transformers import CrossEncoder

    store = initialize_default_store.__wrapped__()
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    tests = pd.read_csv("data/evaluation_questions.csv")
    answerable = tests[
        tests["question_type"].isin(["direct_factual", "paraphrased"])
        & tests["expected_source_ids"].notna()
    ]
    hit1 = hit3 = hit5 = mrr = 0
    eligible = len(answerable)
    for _, row in answerable.iterrows():
        results, _ = semantic_retrieve(
            store["index"], store["documents"], str(row["question"]), 20
        )
        scores = reranker.predict([
            (str(row["question"]), item["question"] + " " + item["answer"])
            for item in results
        ])
        reranked = [
            item
            for _, item in sorted(
                zip(scores, results),
                key=lambda pair: float(pair[0]),
                reverse=True,
            )
        ]
        ids = [item["record_id"] for item in reranked[:5]]
        expected = str(row["expected_source_ids"])
        hit1 += expected in ids[:1]
        hit3 += expected in ids[:3]
        hit5 += expected in ids[:5]
        mrr += next(
            (1.0 / (rank + 1) for rank, record_id in enumerate(ids) if record_id == expected),
            0.0,
        )
        if expected not in ids:
            print("FAIL", row["test_id"], row["question"], "expected", expected, "retrieved", ids)
    print({
        "hit_rate_at_1": hit1 / eligible,
        "hit_rate_at_3": hit3 / eligible,
        "hit_rate_at_5": hit5 / eligible,
        "mean_reciprocal_rank": mrr / eligible,
        "eligible_questions": eligible,
    })


if __name__ == "__main__":
    main()
