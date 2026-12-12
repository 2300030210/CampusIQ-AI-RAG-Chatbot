"""Semantic retrieval and result formatting."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from functools import lru_cache

from src.embeddings import embed_texts


def remove_duplicate_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for result in results:
        record_id = result["record_id"]
        if record_id not in seen:
            seen.add(record_id)
            unique.append(result)
    return unique


def semantic_retrieve(index, metadata: list[dict[str, Any]], query: str,
                      top_k: int = 5) -> tuple[list[dict[str, Any]], float]:
    started = time.perf_counter()
    query_vector = embed_texts([query], batch_size=1)
    scores, positions = index.search(
        np.ascontiguousarray(query_vector, dtype=np.float32),
        max(top_k, 1),
    )
    results: list[dict[str, Any]] = []
    for position, score in zip(positions[0], scores[0]):
        if position < 0:
            continue
        document = metadata[int(position)].copy()
        document["score"] = float(score)
        document["vector_position"] = int(position)
        results.append(document)
    elapsed_ms = (time.perf_counter() - started) * 1000
    return remove_duplicate_results(results), elapsed_ms


@lru_cache(maxsize=1)
def load_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank_retrieve(index, metadata: list[dict[str, Any]], query: str,
                    top_k: int = 5) -> tuple[list[dict[str, Any]], float]:
    started = time.perf_counter()
    candidates, _ = semantic_retrieve(index, metadata, query, top_k=max(20, top_k))
    if not candidates:
        return [], (time.perf_counter() - started) * 1000
    reranker = load_reranker()
    scores = reranker.predict([
        (query, item["question"] + " " + item["answer"])
        for item in candidates
    ])
    reranked = [
        item
        for _, item in sorted(
            zip(scores, candidates),
            key=lambda pair: float(pair[0]),
            reverse=True,
        )
    ]
    elapsed_ms = (time.perf_counter() - started) * 1000
    return reranked[:top_k], elapsed_ms
