"""TF-IDF and reciprocal-rank-fusion retrieval."""
from __future__ import annotations

from typing import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def keyword_retrieve(documents: list[dict], query: str, top_k: int = 5) -> list[dict]:
    corpus = [document["text"] for document in documents]
    if not corpus:
        return []
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform(corpus + [query])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    positions = scores.argsort()[::-1][:top_k]
    results: list[dict] = []
    for position in positions:
        document = documents[int(position)].copy()
        document["keyword_score"] = float(scores[position])
        results.append(document)
    return results


def reciprocal_rank_fusion(result_sets: Iterable[list[dict]], k: int = 60) -> list[dict]:
    rankings: dict[str, float] = {}
    record_documents: dict[str, dict] = {}
    for results in result_sets:
        for rank, document in enumerate(results, start=1):
            record_id = document["record_id"]
            rankings[record_id] = rankings.get(record_id, 0.0) + 1.0 / (k + rank)
            record_documents.setdefault(record_id, document)
    return [
        {**record_documents[record_id], "rrf_score": score}
        for record_id, score in sorted(rankings.items(), key=lambda item: item[1], reverse=True)
    ]
