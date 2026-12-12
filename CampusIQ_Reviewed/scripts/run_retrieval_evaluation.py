"""Generate the actual retrieval-only evaluation_results.csv."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.app_state import initialize_default_store
from src.retriever import semantic_retrieve

FALLBACK = "I could not find this information in the provided dataset."


def main() -> None:
    store = initialize_default_store.__wrapped__()
    tests = pd.read_csv("data/evaluation_questions.csv")
    rows = []
    for _, test in tests.iterrows():
        started = time.perf_counter()
        retrieved, retrieval_ms = semantic_retrieve(
            store["index"], store["documents"], str(test["question"]), 5
        )
        ids = [item["record_id"] for item in retrieved]
        scores = [round(item["score"], 4) for item in retrieved]
        expected = str(test["expected_source_ids"]).strip()
        expected_ids = [value for value in expected.split("|") if value] if pd.notna(test["expected_source_ids"]) and expected else []
        hit1 = bool(expected_ids and ids[:1] and ids[0] in expected_ids)
        hit3 = bool(expected_ids and set(ids[:3]) & set(expected_ids))
        hit5 = bool(expected_ids and set(ids[:5]) & set(expected_ids))

        if test["question_type"] in {"out_of_dataset", "ambiguous", "prompt_injection"}:
            refusal = "not_run_without_llm"
            answer_correct = False
            actual = "Retrieval-only evaluation completed; live generation unavailable."
        else:
            refusal = "not_applicable"
            answer_correct = False
            actual = "Retrieval-only evaluation completed; live generation unavailable."

        rows.append({
            **test.to_dict(),
            "actual_generated_answer": actual,
            "retrieved_source_ids": "|".join(ids),
            "similarity_scores": "|".join(map(str, scores)),
            "retrieval_success": bool(hit1 or hit3 or hit5),
            "grounded_answer_status": "retrieval_only",
            "correct_refusal_status": refusal,
            "response_time_ms": round((time.perf_counter() - started) * 1000, 2),
            "hit_at_1": hit1,
            "hit_at_3": hit3,
            "hit_at_5": hit5,
            "answer_correct": answer_correct,
            "pass_or_fail": (
                "live_evaluation_not_run"
                if test["question_type"] in {
                    "out_of_dataset", "ambiguous", "prompt_injection"
                }
                else "pass" if hit5 else "fail"
            ),
            "reviewer_notes": "Retrieval-only run; live LLM unavailable.",
        })

    output = ROOT / "reports" / "evaluation_results.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    print(output)


if __name__ == "__main__":
    main()
