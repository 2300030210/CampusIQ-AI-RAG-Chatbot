"""Evaluation dashboard with genuine, clearly labeled test execution."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.app_state import initialize_default_store
from src.evaluation import build_test_report, calculate_metrics
from src.grounding import FALLBACK
from src.rag_pipeline import run_rag

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env", override=False)
REPORTS_DIR = ROOT_DIR / "reports"
RESULTS_PATH = REPORTS_DIR / "evaluation_results.csv"
REPORT_PATH = REPORTS_DIR / "test_report.md"

st.title("Evaluation Dashboard", icon=":material/analytics:")

if "knowledge_store" not in st.session_state:
    st.session_state.knowledge_store = initialize_default_store()
store = st.session_state.knowledge_store

evaluation_path = "data/evaluation_questions.csv"
try:
    tests = pd.read_csv(ROOT_DIR / evaluation_path)
except FileNotFoundError:
    tests = pd.DataFrame()

if tests.empty:
    st.info("Not evaluated: the evaluation question file is unavailable.")
    st.stop()

if "evaluation_results" not in st.session_state:
    if RESULTS_PATH.exists():
        st.caption("A previous evaluation report is loaded. Run evaluation to refresh it.")
    else:
        st.caption("No evaluation run has completed yet.")

if st.button("Run retrieval + live LLM evaluation", icon=":material/play_arrow:", type="primary"):
    settings = st.session_state.settings
    provider = settings["llm_provider"]
    model = settings["model"] if provider == "groq" else settings["ollama_model"]
    live_llm = (
        st.session_state.get("llm_connection_status", "").startswith("Connected")
        and st.session_state.get("llm_connection_provider") == provider
        and st.session_state.get("llm_connection_model") == model
    )
    if not live_llm:
        st.info(
            "The selected provider/model has not passed Test connection in Settings. "
            "This run will execute retrieval checks only."
        )
    progress = st.progress(0)
    rows = []
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    for position, test in tests.iterrows():
        question = str(test["question"])
        if live_llm:
            result = run_rag(
                question,
                store["index"],
                store["documents"],
                provider=provider,
                model=model,
                retrieval_method=settings["retrieval_method"],
                top_k=settings["top_k"],
                threshold=settings["threshold"],
                temperature=settings["temperature"],
                max_tokens=settings["max_tokens"],
            )
            actual = result["answer"]
            retrieved_ids = [document["record_id"] for document in result["retrieved"]]
            scores = [round(float(document.get("score", 0.0)), 4) for document in result["retrieved"]]
            response_ms = result["total_ms"]
            grounded_status = "grounded" if result["supported"] else "unsupported"
            technical_error = result["technical_error"] or ""
            cited_ids = [str(record_id) for record_id in result["source_ids"]]
            evidence = result["evidence"]
            generation_ms = result["generation_ms"]
            retrieval_ms = result["retrieval_ms"]
            live_status = (
                "technical_error"
                if technical_error
                else "completed"
                if generation_ms > 0
                else "not_called_ambiguous"
                if result.get("ambiguity_detected", False)
                else "not_called_insufficient_evidence"
            )
            citations_valid = bool(
                result["supported"]
                and cited_ids
                and set(cited_ids).issubset(set(retrieved_ids))
            )
            citation_status = (
                "not_verified_technical_error"
                if technical_error
                else "verified"
                if citations_valid
                else "not_applicable_fallback"
                if actual == FALLBACK
                else "rejected_by_grounding"
            )
        else:
            from src.retriever import semantic_retrieve

            retrieved, retrieval_ms = semantic_retrieve(
                store["index"], store["documents"], question, settings["top_k"]
            )
            actual = "Retrieval-only evaluation completed; live generation unavailable."
            retrieved_ids = [document["record_id"] for document in retrieved]
            scores = [round(float(document.get("score", 0.0)), 4) for document in retrieved]
            response_ms = retrieval_ms
            grounded_status = "retrieval_only"
            technical_error = ""
            cited_ids = []
            evidence = []
            generation_ms = 0.0
            live_status = "retrieval_only"
            citations_valid = False
            citation_status = "not_run"

        expected_source_ids = test["expected_source_ids"]
        expected_ids = (
            str(expected_source_ids).split("|")
            if pd.notna(expected_source_ids) and str(expected_source_ids)
            else []
        )
        hit1 = bool(expected_ids and retrieved_ids[:1] and retrieved_ids[0] in expected_ids)
        hit3 = bool(expected_ids and set(retrieved_ids[:3]) & set(expected_ids))
        hit5 = bool(expected_ids and set(retrieved_ids[:5]) & set(expected_ids))
        is_refusal_question = test["question_type"] in {
            "out_of_dataset",
            "ambiguous",
            "prompt_injection",
        }
        expected_answer = (
            str(test["expected_answer"]).strip()
            if pd.notna(test["expected_answer"])
            else ""
        )
        refusal_status = "not_applicable"
        if is_refusal_question and live_llm and not technical_error:
            refusal_status = "correct" if actual == FALLBACK else "incorrect"
        elif is_refusal_question:
            refusal_status = "not_run"
        answer_correct = None
        if live_llm and not technical_error:
            if is_refusal_question:
                answer_correct = actual == FALLBACK
            elif expected_answer:
                answer_correct = actual == expected_answer
        if technical_error:
            correctness_status = "not_scored_provider_error"
        elif is_refusal_question and live_llm:
            correctness_status = (
                "automated_exact_match" if answer_correct else "automated_mismatch"
            )
        elif expected_answer and live_llm:
            correctness_status = (
                "automated_exact_match" if answer_correct else "automated_mismatch"
            )
        elif not live_llm:
            correctness_status = "not_scored_live_not_run"
        else:
            correctness_status = "not_scored_missing_ground_truth"

        if not live_llm and is_refusal_question:
            pass_status = "live_evaluation_not_run"
        elif technical_error:
            pass_status = "technical_error"
        elif is_refusal_question:
            pass_status = "pass" if refusal_status == "correct" else "fail"
        elif not live_llm:
            pass_status = "pass" if hit5 else "fail"
        else:
            pass_status = "pass" if hit5 and grounded_status == "grounded" else "fail"
        human_review_status = (
            "not_evaluated_live_not_run"
            if not live_llm
            else "not_required_for_exact_fallback_check"
            if is_refusal_question and not technical_error
            else "pending_human_review"
        )

        rows.append({
            **test.to_dict(),
            "actual_generated_answer": actual,
            "retrieved_source_ids": "|".join(retrieved_ids),
            "cited_source_ids": "|".join(cited_ids),
            "verified_evidence": json.dumps(evidence, ensure_ascii=True),
            "source_citations_valid": citations_valid,
            "citation_status": citation_status,
            "similarity_scores": "|".join(map(str, scores)),
            "retrieval_success": bool(hit1 or hit3 or hit5),
            "grounded_answer_status": grounded_status,
            "correct_refusal_status": refusal_status,
            "answer_correctness_status": correctness_status,
            "human_review_status": human_review_status,
            "live_llm_status": live_status,
            "technical_error": technical_error,
            "retrieval_time_ms": round(float(retrieval_ms), 2),
            "generation_time_ms": round(float(generation_ms), 2),
            "response_time_ms": round(response_ms, 2),
            "evaluation_timestamp_utc": generated_at,
            "hit_at_1": hit1,
            "hit_at_3": hit3,
            "hit_at_5": hit5,
            "answer_correct": answer_correct,
            "pass_or_fail": pass_status,
        })
        progress.progress((position + 1) / len(tests))

    results = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    report = build_test_report(
        results,
        provider=provider,
        model=model,
        live_llm=live_llm,
        generated_at=generated_at,
    )
    REPORT_PATH.write_text(report, encoding="utf-8")
    st.session_state.evaluation_results = results
    if live_llm:
        st.success(
            "Retrieval and live LLM evaluation completed. "
            "CSV and Markdown reports were saved in reports/."
        )
    else:
        st.success(
            "Retrieval evaluation completed. Live generation was not run; "
            "see the report for the exact status."
        )

if "evaluation_results" in st.session_state:
    results = st.session_state.evaluation_results
else:
    if RESULTS_PATH.exists():
        results = pd.read_csv(RESULTS_PATH)
    else:
        results = pd.DataFrame()

if not results.empty:
    metrics = calculate_metrics(results)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hit Rate@1", f"{metrics['hit_rate_at_1']:.1%}", border=True)
    c2.metric("Hit Rate@3", f"{metrics['hit_rate_at_3']:.1%}", border=True)
    c3.metric("Hit Rate@5", f"{metrics['hit_rate_at_5']:.1%}", border=True)
    c4.metric("MRR", f"{metrics['mean_reciprocal_rank']:.3f}", border=True)
    st.caption(
        f"Retrieval denominator: {metrics['retrieval_eligible_questions']} answerable "
        f"questions with valid source IDs."
    )
    if "answer_correctness_status" in results:
        exact_matches = pd.to_numeric(
            results.get("answer_correct", pd.Series(dtype=float)), errors="coerce"
        ).dropna()
        answerable_without_ground_truth = int(
            (
                results["question_type"].isin(["direct_factual", "paraphrased"])
                & results.get("expected_answer", pd.Series("", index=results.index))
                .fillna("")
                .astype(str)
                .str.strip()
                .eq("")
            ).sum()
        )
        live_c1, live_c2, live_c3, live_c4 = st.columns(4)
        live_c1.metric(
            "Expected-answer exact match",
            f"{exact_matches.mean():.1%}" if not exact_matches.empty else "N/A",
            border=True,
        )
        live_c2.metric(
            "Grounded response rate",
            f"{metrics['grounded_answer_rate']:.1%}",
            border=True,
        )
        live_c3.metric(
            "Correct refusal rate",
            f"{metrics['correct_refusal_rate']:.1%}",
            border=True,
        )
        live_c4.metric(
            "Mean response latency",
            f"{metrics['average_response_latency_ms']:.0f} ms",
            border=True,
        )
        st.caption(
            f"Exact match is scored only when expected_answer is provided. "
            f"{answerable_without_ground_truth} answerable cases lack reference answers "
            "and require human correctness review."
        )

    chart1, chart2 = st.columns(2)
    with chart1:
        performance = pd.DataFrame({
            "Metric": ["Hit@1", "Hit@3", "Hit@5", "Evaluated pass rate"],
            "Value": [
                metrics["hit_rate_at_1"],
                metrics["hit_rate_at_3"],
                metrics["hit_rate_at_5"],
                metrics["pass_rate"],
            ],
        })
        st.bar_chart(performance, x="Metric", y="Value",
                     alt="Retrieval hit rates and test pass rate")
    with chart2:
        pass_fail = results["pass_or_fail"].value_counts().rename_axis("status").reset_index(name="count")
        st.bar_chart(pass_fail, x="status", y="count",
                     alt="Passed versus failed evaluation tests")

    st.subheader("Evaluation results")
    st.dataframe(results, hide_index=True, alt="Actual evaluation test results")
    st.download_button(
        "Export results CSV",
        results.to_csv(index=False).encode("utf-8"),
        "campusiq_evaluation_results.csv",
        "text/csv",
        icon=":material/download:",
    )
    if REPORT_PATH.exists():
        st.download_button(
            "Download test report",
            REPORT_PATH.read_bytes(),
            "test_report.md",
            "text/markdown",
            icon=":material/download:",
        )
