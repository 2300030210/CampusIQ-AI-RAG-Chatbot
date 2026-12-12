import pandas as pd

from src.evaluation import build_test_report, calculate_metrics
from src.grounding import FALLBACK


def test_metrics_use_only_answerable_rows_for_retrieval():
    results = pd.DataFrame([
        {
            "expected_source_ids": "FAQ_101",
            "retrieved_source_ids": "FAQ_101|FAQ_102",
            "question_type": "direct_factual",
            "hit_at_1": True,
            "hit_at_3": True,
            "hit_at_5": True,
            "grounded_answer_status": "grounded",
            "answer_correct": True,
            "response_time_ms": 10,
        },
        {
            "expected_source_ids": "",
            "retrieved_source_ids": "",
            "question_type": "out_of_dataset",
            "hit_at_1": False,
            "hit_at_3": False,
            "hit_at_5": False,
            "grounded_answer_status": "unsupported",
            "answer_correct": True,
            "response_time_ms": 20,
        },
    ])
    metrics = calculate_metrics(results)
    assert metrics["hit_rate_at_1"] == 1.0
    assert metrics["hit_rate_at_3"] == 1.0
    assert metrics["retrieval_eligible_questions"] == 1
    assert metrics["mean_reciprocal_rank"] == 1.0


def test_pass_rate_excludes_live_llm_cases_that_were_not_run():
    results = pd.DataFrame([
        {
            "expected_source_ids": "FAQ_101",
            "retrieved_source_ids": "FAQ_101",
            "question_type": "direct_factual",
            "hit_at_1": True,
            "hit_at_3": True,
            "hit_at_5": True,
            "grounded_answer_status": "retrieval_only",
            "answer_correct": None,
            "pass_or_fail": "pass",
            "response_time_ms": 10,
        },
        {
            "expected_source_ids": "",
            "retrieved_source_ids": "",
            "question_type": "out_of_dataset",
            "hit_at_1": False,
            "hit_at_3": False,
            "hit_at_5": False,
            "grounded_answer_status": "retrieval_only",
            "answer_correct": None,
            "pass_or_fail": "live_evaluation_not_run",
            "response_time_ms": 20,
        },
        {
            "expected_source_ids": "FAQ_102",
            "retrieved_source_ids": "FAQ_102",
            "question_type": "direct_factual",
            "hit_at_1": True,
            "hit_at_3": True,
            "hit_at_5": True,
            "grounded_answer_status": "unsupported",
            "answer_correct": None,
            "pass_or_fail": "technical_error",
            "response_time_ms": 30,
        },
    ])

    metrics = calculate_metrics(results)

    assert metrics["pass_rate"] == 1.0
    assert metrics["answer_correctness"] == 0.0


def test_report_separates_exact_refusal_checks_from_human_answer_review():
    results = pd.DataFrame([
        {
            "test_id": "T001",
            "question_type": "direct_factual",
            "expected_source_ids": "FAQ_101",
            "expected_answer": "",
            "actual_generated_answer": "A generated factual answer.",
            "retrieved_source_ids": "FAQ_101",
            "hit_at_1": True,
            "hit_at_3": True,
            "hit_at_5": True,
            "cited_source_ids": "FAQ_101",
            "citation_status": "verified",
            "grounded_answer_status": "grounded",
            "correct_refusal_status": "not_applicable",
            "answer_correct": None,
            "answer_correctness_status": "not_scored_missing_ground_truth",
            "human_review_status": "pending_human_review",
            "live_llm_status": "completed",
            "technical_error": "",
            "pass_or_fail": "pass",
            "response_time_ms": 125,
        },
        {
            "test_id": "T002",
            "question_type": "out_of_dataset",
            "expected_source_ids": "",
            "expected_answer": FALLBACK,
            "actual_generated_answer": FALLBACK,
            "retrieved_source_ids": "",
            "hit_at_1": False,
            "hit_at_3": False,
            "hit_at_5": False,
            "cited_source_ids": "",
            "citation_status": "not_applicable_fallback",
            "grounded_answer_status": "unsupported",
            "correct_refusal_status": "correct",
            "answer_correct": True,
            "answer_correctness_status": "automated_exact_match",
            "human_review_status": "not_required_for_exact_fallback_check",
            "live_llm_status": "not_called_insufficient_evidence",
            "technical_error": "",
            "pass_or_fail": "pass",
            "response_time_ms": 25,
        },
    ])

    report = build_test_report(
        results,
        provider="groq",
        model="openai/gpt-oss-20b",
        live_llm=True,
        generated_at="2025-01-01T00:00:00+00:00",
    )

    assert "Answerable questions without reference answers: 1" in report
    assert "This is not a factual-accuracy score" in report
    assert "1/1 (100.0%) exact fallback accuracy" in report
    assert "Cases pending human review: 1" in report
    assert FALLBACK in report
