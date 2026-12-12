"""Grounding, fallback, and evidence verification."""
from __future__ import annotations

import json
import re
from typing import Any

FALLBACK = "I could not find this information in the provided dataset."


def is_underspecified_query(query: str) -> bool:
    generic_targets = {
        "amount",
        "charge",
        "charges",
        "cost",
        "costs",
        "fee",
        "fees",
        "help",
        "information",
        "price",
        "prices",
        "support",
    }
    stopwords = {
        "a",
        "an",
        "can",
        "do",
        "get",
        "i",
        "is",
        "me",
        "my",
        "of",
        "please",
        "the",
        "what",
        "where",
        "which",
        "who",
        "you",
    }
    terms = [
        term
        for term in re.findall(r"[a-z0-9]+", query.casefold())
        if term not in stopwords
    ]
    return bool(terms) and len(terms) <= 3 and all(term in generic_targets for term in terms)


def context_is_sufficient(query: str, documents: list[dict], threshold: float) -> bool:
    if not documents:
        return False
    return float(documents[0].get("score", 0.0)) >= threshold


def evidence_supported(answer: str, evidence: list[str],
                       documents: list[dict]) -> bool:
    if not evidence or not answer or answer == FALLBACK:
        return False
    combined = "\n".join(
        f"{doc['question']} {doc['answer']} {doc['text']}" for doc in documents
    ).casefold()
    for snippet in evidence:
        normalized = str(snippet).strip().casefold()
        if normalized and normalized in combined:
            return True
    return False


def parse_and_verify_structured_answer(content: str, documents: list[dict]) -> dict[str, Any]:
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return {"answer": FALLBACK, "source_ids": [], "evidence": [], "supported": False}

    answer = str(payload.get("answer", "")).strip()
    source_ids = payload.get("source_ids", [])
    evidence = payload.get("evidence", [])
    if not isinstance(source_ids, list):
        source_ids = []
    if not isinstance(evidence, list):
        evidence = []
    evidence = [str(item).strip() for item in evidence if str(item).strip()]
    retrieved_ids = {str(doc["record_id"]) for doc in documents}
    verified_ids = [item for item in source_ids if str(item) in retrieved_ids]
    supported = (
        answer != FALLBACK
        and bool(verified_ids)
        and evidence_supported(answer, evidence, documents)
    )
    if not supported:
        return {"answer": FALLBACK, "source_ids": [], "evidence": [], "supported": False}
    return {
        "answer": answer,
        "source_ids": verified_ids,
        "evidence": evidence,
        "supported": True,
    }
