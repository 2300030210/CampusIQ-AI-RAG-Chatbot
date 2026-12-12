from src.grounding import FALLBACK
from src.rag_pipeline import run_rag


def test_empty_query_returns_fallback_without_retrieval():
    result = run_rag("", None, [])
    assert result["answer"] == FALLBACK


def test_underspecified_query_falls_back_without_calling_the_model(monkeypatch):
    document = {
        "record_id": "FAQ_003",
        "question": "Is there an application fee?",
        "answer": "The application fee is 1,500 demonstration credits.",
        "text": "The application fee is 1,500 demonstration credits.",
        "category": "Admissions",
        "score": 0.6,
    }
    monkeypatch.setattr(
        "src.rag_pipeline.semantic_retrieve",
        lambda *_args, **_kwargs: ([document], 1.0),
    )

    def unexpected_generation(**_kwargs):
        raise AssertionError("an underspecified question must not call the model")

    monkeypatch.setattr("src.rag_pipeline.generate_answer", unexpected_generation)
    result = run_rag("What is the fee?", None, [document])

    assert result["answer"] == FALLBACK
    assert result["ambiguity_detected"] is True
    assert result["supported"] is False
