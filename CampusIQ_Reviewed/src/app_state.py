"""Shared RAG store initialization for the Streamlit app."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import DATA_DIR, VECTOR_STORE_DIR
from src.document_builder import build_documents
from src.embeddings import dataset_fingerprint, embed_texts
from src.preprocessing import clean_dataset
from src.vector_store import build_index, load_index, save_index
from src.data_loader import load_csv


@st.cache_resource
def initialize_default_store() -> dict:
    raw_path = DATA_DIR / "raw" / "campusiq_faq_original.csv"
    processed_path = DATA_DIR / "processed" / "campusiq_faq_cleaned.csv"
    raw = load_csv(raw_path)
    cleaned, summary = clean_dataset(raw)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(processed_path, index=False)

    documents = build_documents(cleaned)
    fingerprint = dataset_fingerprint([document["text"] for document in documents])
    rebuild = True
    try:
        index, vectors, payload = load_index(VECTOR_STORE_DIR)
        rebuild = (
            payload.get("fingerprint") != fingerprint
            or getattr(index, "d", None) != 384
            or getattr(index, "ntotal", None) != len(documents)
        )
    except (FileNotFoundError, OSError, RuntimeError):
        index = None
        vectors = None

    if rebuild:
        vectors = embed_texts([document["text"] for document in documents])
        index = build_index(vectors)
        save_index(index, vectors, documents, fingerprint, VECTOR_STORE_DIR)

    return {
        "raw": raw,
        "cleaned": cleaned,
        "summary": summary,
        "documents": documents,
        "index": index,
        "vectors": vectors,
        "fingerprint": fingerprint,
    }
