import numpy as np

from src.embeddings import load_embedding_model
from src.vector_store import build_index


def test_embedding_model_load_disables_library_progress(monkeypatch):
    import sentence_transformers
    import transformers.utils.logging

    calls = []
    monkeypatch.setattr(
        transformers.utils.logging,
        "disable_progress_bar",
        lambda: calls.append("disabled"),
    )
    monkeypatch.setattr(
        sentence_transformers,
        "SentenceTransformer",
        lambda model_name: model_name,
    )
    load_embedding_model.cache_clear()

    assert load_embedding_model("test-model") == "test-model"
    assert calls == ["disabled"]
    load_embedding_model.cache_clear()


def test_vector_index_accepts_normalized_vectors():
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    index = build_index(vectors)
    assert index.d == 2
    assert index.ntotal == 2
