"""End-to-end RAG orchestration."""
from __future__ import annotations

import time
from typing import Any

from src.grounding import (
    FALLBACK,
    context_is_sufficient,
    is_underspecified_query,
    parse_and_verify_structured_answer,
)
from src.hybrid_search import keyword_retrieve, reciprocal_rank_fusion
from src.llm_service import LLMError, generate_answer
from src.prompt_templates import build_system_prompt, build_user_prompt
from src.retriever import rerank_retrieve, semantic_retrieve


def run_rag(question: str, index, documents: list[dict[str, Any]], *,
            provider: str = "groq", model: str = "openai/gpt-oss-20b",
            retrieval_method: str = "semantic", top_k: int = 5,
            threshold: float = 0.35, temperature: float = 0.1,
            max_tokens: int = 700) -> dict[str, Any]:
    started = time.perf_counter()
    query = question.strip()
    if not query:
        return {
            "answer": FALLBACK,
            "source_ids": [],
            "evidence": [],
            "supported": False,
            "retrieved": [],
            "retrieval_ms": 0,
            "generation_ms": 0,
            "total_ms": 0,
            "model": model,
            "technical_error": None,
            "prompt_injection_detected": True,
            "ambiguity_detected": False,
        }

    if retrieval_method == "keyword":
        retrieval_started = time.perf_counter()
        retrieved = keyword_retrieve(documents, query, top_k)
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
        for document in retrieved:
            document["score"] = float(document.get("keyword_score", 0.0))
    elif retrieval_method == "hybrid":
        semantic, retrieval_ms = semantic_retrieve(index, documents, query, top_k)
        keyword = keyword_retrieve(documents, query, top_k)
        retrieved = reciprocal_rank_fusion([semantic, keyword])[:top_k]
    elif retrieval_method == "reranked":
        retrieved, retrieval_ms = rerank_retrieve(
            index, documents, query, top_k=max(top_k, 5)
        )
    else:
        retrieved, retrieval_ms = semantic_retrieve(index, documents, query, top_k)

    ambiguity_detected = is_underspecified_query(query)
    if ambiguity_detected or not context_is_sufficient(query, retrieved, threshold):
        return {
            "answer": FALLBACK,
            "source_ids": [],
            "evidence": [],
            "supported": False,
            "retrieved": retrieved,
            "retrieval_ms": retrieval_ms,
            "generation_ms": 0,
            "total_ms": (time.perf_counter() - started) * 1000,
            "model": model,
            "technical_error": None,
            "ambiguity_detected": ambiguity_detected,
        }

    try:
        content, usage = generate_answer(
            provider=provider,
            model=model,
            system_prompt=build_system_prompt(),
            user_prompt=build_user_prompt(query, retrieved),
            temperature=temperature,
            max_tokens=max_tokens,
        )
        generation_ms = float(usage.get("latency_ms", 0))
        verified = parse_and_verify_structured_answer(content, retrieved)
        answer = verified["answer"]
        supported = verified["supported"]
        technical_error = None
    except LLMError as exc:
        answer = str(exc)
        supported = False
        verified = {"source_ids": [], "evidence": []}
        usage = {}
        generation_ms = 0
        technical_error = str(exc)

    return {
        "answer": answer,
        "source_ids": verified["source_ids"],
        "evidence": verified["evidence"],
        "supported": supported,
        "retrieved": retrieved,
        "retrieval_ms": retrieval_ms,
        "generation_ms": generation_ms,
        "total_ms": (time.perf_counter() - started) * 1000,
        "model": model,
        "usage": usage,
        "technical_error": technical_error,
        "ambiguity_detected": False,
    }
