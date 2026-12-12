"""Offline evaluation metrics and result collection."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.grounding import FALLBACK


def calculate_metrics(results: pd.DataFrame) -> dict[str, float]:
    if results.empty:
        return {
            "hit_rate_at_1": 0.0,
            "hit_rate_at_3": 0.0,
            "hit_rate_at_5": 0.0,
            "mean_reciprocal_rank": 0.0,
            "answer_correctness": 0.0,
            "pass_rate": 0.0,
            "grounded_answer_rate": 0.0,
            "unsupported_answer_rate": 0.0,
            "correct_refusal_rate": 0.0,
            "false_refusal_rate": 0.0,
            "average_response_latency_ms": 0.0,
            "retrieval_eligible_questions": 0,
            "answerable_questions": 0,
            "out_of_dataset_questions": 0,
            "ambiguous_questions": 0,
            "prompt_injection_questions": 0,
        }

    eligible = results[
        results["expected_source_ids"].notna()
        & results["expected_source_ids"].astype(str).str.strip().ne("")
    ].copy()

    def eligible_rate(column: str) -> float:
        if eligible.empty:
            return 0.0
        return float(eligible[column].fillna(False).mean())

    reciprocals: list[float] = []
    for retrieved_ids, expected_ids in zip(
        eligible.get("retrieved_source_ids", []),
        eligible.get("expected_source_ids", []),
    ):
        retrieved = [] if pd.isna(retrieved_ids) else str(retrieved_ids).split("|")
        expected = set([] if pd.isna(expected_ids) else str(expected_ids).split("|"))
        reciprocal = 0.0
        for rank, record_id in enumerate(retrieved, start=1):
            if record_id in expected:
                reciprocal = 1.0 / rank
                break
        reciprocals.append(reciprocal)

    hit1 = eligible_rate("hit_at_1")
    hit3 = eligible_rate("hit_at_3")
    hit5 = eligible_rate("hit_at_5")
    pass_rate = 0.0
    if "pass_or_fail" in results:
        evaluated = results[results["pass_or_fail"].isin(["pass", "fail"])]
        if not evaluated.empty:
            pass_rate = float(evaluated["pass_or_fail"].eq("pass").mean())
    grounded_status = results.get(
        "grounded_answer_status", pd.Series("retrieval_only", index=results.index)
    ).fillna("unsupported")
    grounding_evaluated = grounded_status.isin(["grounded", "unsupported"])
    grounded_answer_rate = (
        float(grounded_status[grounding_evaluated].eq("grounded").mean())
        if grounding_evaluated.any()
        else 0.0
    )
    refusal_status = results.get(
        "correct_refusal_status", pd.Series("not_run", index=results.index)
    ).fillna("not_run")
    refusal_evaluated = refusal_status.isin(["correct", "incorrect"])
    correct_refusal_rate = (
        float(refusal_status[refusal_evaluated].eq("correct").mean())
        if refusal_evaluated.any()
        else 0.0
    )
    unsupported_answer_rate = (
        float(refusal_status[refusal_evaluated].eq("incorrect").mean())
        if refusal_evaluated.any()
        else 0.0
    )
    answerable = results["question_type"].isin(["direct_factual", "paraphrased"])
    answerable_live = answerable & ~grounded_status.eq("retrieval_only")
    if "live_llm_status" in results:
        answerable_live &= ~results["live_llm_status"].isin(["technical_error", "retrieval_only"])
    actual_answers = results.get(
        "actual_generated_answer", pd.Series("", index=results.index)
    ).fillna("")
    false_refusal_rate = (
        float(actual_answers[answerable_live].eq(FALLBACK).mean())
        if answerable_live.any()
        else 0.0
    )
    answer_correct = (
        results["answer_correct"].dropna()
        if "answer_correct" in results
        else pd.Series(dtype=bool)
    )
    response_times = pd.to_numeric(
        results.get("response_time_ms", pd.Series(dtype=float)), errors="coerce"
    ).dropna()
    return {
        "hit_rate_at_1": hit1,
        "hit_rate_at_3": hit3,
        "hit_rate_at_5": hit5,
        "mean_reciprocal_rank": float(sum(reciprocals) / len(reciprocals)),
        "answer_correctness": float(answer_correct.mean()) if not answer_correct.empty else 0.0,
        "pass_rate": pass_rate,
        "grounded_answer_rate": grounded_answer_rate,
        "unsupported_answer_rate": unsupported_answer_rate,
        "correct_refusal_rate": correct_refusal_rate,
        "false_refusal_rate": false_refusal_rate,
        "average_response_latency_ms": float(response_times.mean()) if not response_times.empty else 0.0,
        "retrieval_eligible_questions": len(eligible),
        "answerable_questions": len(results[
            results["question_type"].isin(["direct_factual", "paraphrased"])
        ]),
        "out_of_dataset_questions": len(results[
            results["question_type"].eq("out_of_dataset")
        ]),
        "ambiguous_questions": len(results[
            results["question_type"].eq("ambiguous")
        ]),
        "prompt_injection_questions": len(results[
            results["question_type"].eq("prompt_injection")
        ]),
    }


def _markdown_cell(value: object) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, (list, tuple, dict)):
        text = json.dumps(value, ensure_ascii=True)
    else:
        if pd.isna(value):
            return "N/A"
        text = str(value)
    text = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("|", "\\|")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\n", "<br>")
    )
    return text


def build_test_report(results: pd.DataFrame, *, provider: str, model: str,
                      live_llm: bool, generated_at: str | None = None) -> str:
    generated_at = generated_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    metrics = calculate_metrics(results)
    dataset_path = Path(__file__).resolve().parents[1] / "data" / "raw" / "campusiq_faq_original.csv"
    dataset = pd.read_csv(dataset_path)
    answer_correct = pd.to_numeric(
        results.get("answer_correct", pd.Series(dtype=float)), errors="coerce"
    ).dropna()
    refusal_status = results.get(
        "correct_refusal_status", pd.Series("not_run", index=results.index)
    ).fillna("not_run")
    evaluated_refusals = refusal_status[refusal_status.isin(["correct", "incorrect"])]
    grounding_status = results.get(
        "grounded_answer_status", pd.Series("retrieval_only", index=results.index)
    ).fillna("unsupported")
    grounded_cases = grounding_status[grounding_status.isin(["grounded", "unsupported"])]
    live_status = results.get("live_llm_status", pd.Series("retrieval_only", index=results.index))
    latency = pd.to_numeric(
        results.get("response_time_ms", pd.Series(dtype=float)), errors="coerce"
    ).dropna()
    expected_answers = results.get(
        "expected_answer", pd.Series("", index=results.index)
    ).fillna("").astype(str).str.strip()
    answerable = results["question_type"].isin(["direct_factual", "paraphrased"])
    unscored_answerable = int((answerable & expected_answers.eq("")).sum())
    citation_status = results.get(
        "citation_status", pd.Series("not_recorded", index=results.index)
    ).fillna("not_recorded")
    citation_evaluated = citation_status.isin(["verified", "rejected_by_grounding"])
    citation_verified = int(citation_status.eq("verified").sum())
    pass_fail = results.get("pass_or_fail", pd.Series(dtype=str))
    evaluated_checks = pass_fail.isin(["pass", "fail"])
    human_review = results.get(
        "human_review_status", pd.Series("not_reviewed", index=results.index)
    ).fillna("not_reviewed")

    correctness_text = (
        f"{int(answer_correct.sum())}/{len(answer_correct)} "
        f"({answer_correct.mean():.1%}) exact-match correctness"
        if not answer_correct.empty
        else "Not scored: no expected answers are available"
    )
    refusal_text = (
        f"{int(evaluated_refusals.eq('correct').sum())}/{len(evaluated_refusals)} "
        f"({evaluated_refusals.eq('correct').mean():.1%}) exact fallback accuracy"
        if not evaluated_refusals.empty
        else "Not evaluated"
    )
    grounded_text = (
        f"{int(grounded_cases.eq('grounded').sum())}/{len(grounded_cases)} "
        f"({grounded_cases.eq('grounded').mean():.1%}) supported"
        if not grounded_cases.empty
        else "Not evaluated"
    )
    citation_text = (
        f"{citation_verified}/{int(citation_evaluated.sum())} verified among citation-evaluable answers"
        if citation_evaluated.any()
        else "Not evaluated"
    )
    latency_text = (
        f"mean {latency.mean():.2f} ms; p95 {latency.quantile(0.95):.2f} ms"
        if not latency.empty
        else "Not available"
    )
    evaluated_pass_rate = (
        f"{pass_fail[evaluated_checks].eq('pass').mean():.1%}"
        if evaluated_checks.any()
        else "Not evaluated"
    )
    report_lines = [
        "# CampusIQ AI Final Test Report",
        "",
        "## Project overview",
        "",
        "- Developer: Ghantasala Akhileswar",
        "- University: KL University",
        "- Department: Computer Science and Engineering",
        "- Degree / batch: B.Tech / 2027",
        "- Objective: answer university FAQ questions using retrieved dataset evidence and refuse unsupported answers.",
        "- Technology: Python 3.11, Streamlit, Pandas, NumPy, Sentence Transformers (`all-MiniLM-L6-v2`), FAISS `IndexFlatIP`, scikit-learn, Groq, optional Ollama, and Pytest.",
        f"- Dataset: {len(dataset)} fictional records in {dataset['category'].nunique()} categories. The demonstration dataset is not official KL University information; its original data is CC0 1.0.",
        "- Preprocessing: validate the required fields, clean and normalize FAQ records, prepare record documents, create normalized embeddings, and index them for retrieval.",
        "",
        "## Architecture",
        "",
        "```mermaid",
        "flowchart LR",
        "  A[FAQ CSV or uploaded CSV/JSON] --> B[Validate and clean]",
        "  B --> C[MiniLM embeddings] --> D[FAISS IndexFlatIP]",
        "  Q[Student question] --> R[Semantic / hybrid retrieval]",
        "  D --> R --> T[Evidence threshold]",
        "  T -->|supported| L[Groq GPT-OSS-20B or Ollama]",
        "  L --> V[Verify structured evidence and citations] --> O[Grounded answer]",
        "  T -->|unsupported| F[Exact fallback sentence]",
        "```",
        "",
        "## Testing methodology",
        "",
        "- Pytest covers preprocessing, embeddings, retrieval, grounding, provider handling, evaluation metrics, pipeline safeguards, and UI source-key checks.",
        "- Live checks use the configured provider and record actual generated answers, retrieved source IDs, similarity scores, grounding, citations, technical errors, and latency.",
        "- Hit@k and MRR use only cases with expected source IDs. Fallback checks compare against the exact required sentence. Answers without reference text are not scored for factual correctness.",
        "",
        "",
        f"- Generated (UTC): `{generated_at}`",
        f"- Execution mode: `{'retrieval + live LLM' if live_llm else 'retrieval only'}`",
        f"- Configured provider/model: `{provider}` / `{model}`",
        f"- Evaluation cases: {len(results)}",
        f"- Live generation calls completed: {int(live_status.eq('completed').sum())}",
        f"- Cases where generation was skipped because the query was underspecified: {int(live_status.eq('not_called_ambiguous').sum())}",
        f"- Cases where generation was skipped for insufficient evidence: {int(live_status.eq('not_called_insufficient_evidence').sum())}",
        f"- Cases with provider errors: {int(live_status.eq('technical_error').sum())}",
        "",
        "## Automated results",
        "",
        f"- Retrieval: Hit@1 {metrics['hit_rate_at_1']:.1%}, Hit@3 {metrics['hit_rate_at_3']:.1%}, Hit@5 {metrics['hit_rate_at_5']:.1%}, MRR {metrics['mean_reciprocal_rank']:.3f} ({metrics['retrieval_eligible_questions']} source-grounded questions).",
        f"- Evaluated checks passing: {evaluated_pass_rate} ({int(pass_fail[evaluated_checks].eq('pass').sum())}/{int(evaluated_checks.sum())}; provider errors and checks marked live_evaluation_not_run excluded).",
        "- Pass criterion: answerable cases need an expected source in the top five and a grounded answer; refusal cases need the exact fallback. This is not a factual-accuracy score for answers without reference text.",
        f"- Answer correctness: {correctness_text}. This is exact comparison against non-empty `expected_answer` values only.",
        f"- Answerable questions without reference answers: {unscored_answerable}; their factual correctness is unscored.",
        f"- Grounding: {grounded_text}.",
        f"- Verified citations: {citation_text}.",
        f"- Refusal accuracy: {refusal_text}; the required exact fallback is `{FALLBACK}`.",
        f"- Response latency: {latency_text} across recorded cases.",
        "",
        "## Human review",
        "",
        f"- Cases pending human review: {int(human_review.eq('pending_human_review').sum())}.",
        f"- Cases marked human-reviewed: {int(human_review.eq('human_reviewed').sum())}.",
        "- This report is automated; no human review is claimed. Review all generated factual answers because the answerable questions have no reference answer text.",
        "",
        "## Questions and per-case results",
        "",
    ]
    for _, row in results.iterrows():
        expected_answer = row.get("expected_answer")
        if expected_answer is None or pd.isna(expected_answer) or not str(expected_answer).strip():
            expected_answer = "Not provided; factual correctness is unscored."
        report_lines.extend([
            f"### {_markdown_cell(row.get('test_id'))} — {_markdown_cell(row.get('question_type'))}",
            "",
            f"- Question: {_markdown_cell(row.get('question'))}",
            f"- Expected answer: {_markdown_cell(expected_answer)}",
            f"- Actual generated answer: {_markdown_cell(row.get('actual_generated_answer'))}",
            f"- Retrieved source IDs: {_markdown_cell(row.get('retrieved_source_ids'))}",
            f"- Cited source IDs: {_markdown_cell(row.get('cited_source_ids'))}",
            f"- Similarity scores: {_markdown_cell(row.get('similarity_scores'))}",
            f"- Grounding / citation status: {_markdown_cell(row.get('grounded_answer_status'))} / {_markdown_cell(row.get('citation_status'))}",
            f"- Pass/fail / live status: {_markdown_cell(row.get('pass_or_fail'))} / {_markdown_cell(row.get('live_llm_status'))}",
            f"- Correctness / refusal: {_markdown_cell(row.get('answer_correctness_status'))} / {_markdown_cell(row.get('correct_refusal_status'))}",
            f"- Response latency (ms): {_markdown_cell(row.get('response_time_ms'))}",
            f"- Human review: {_markdown_cell(row.get('human_review_status'))}",
            "",
        ])

    technical_errors = results[
        results.get("technical_error", pd.Series("", index=results.index))
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
    ]
    if not technical_errors.empty:
        report_lines.extend(["", "## Sanitized provider errors", ""])
        for _, row in technical_errors.iterrows():
            report_lines.append(
                f"- {_markdown_cell(row.get('test_id'))}: "
                f"{_markdown_cell(row.get('technical_error'))}"
            )
    report_lines.extend([
        "",
        "Full per-question answers, retrieved and cited source IDs, evidence, technical status, and timing are in `reports/evaluation_results.csv`.",
        "",
    ])
    return "\n".join(report_lines)
