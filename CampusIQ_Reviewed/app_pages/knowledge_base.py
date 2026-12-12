"""Custom dataset knowledge base management."""
from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from src.app_state import initialize_default_store
from src.data_loader import load_csv, load_json
from src.preprocessing import clean_dataset
from src.document_builder import build_documents
from src.embeddings import dataset_fingerprint, embed_texts
from src.vector_store import build_index

st.title("Knowledge Base", icon=":material/library_books:")
st.caption("Upload datasets for this browser session only.")

if "knowledge_store" not in st.session_state:
    st.session_state.knowledge_store = initialize_default_store()

with st.container(border=True):
    st.subheader("Upload a dataset")
    st.write(
        "CSV and JSON files are supported. External cloud inference will send only "
        "the retrieved context and current question to the selected provider."
    )
    uploaded = st.file_uploader(
        "Dataset file",
        type=["csv", "json"],
        accept_multiple_files=False,
    )

    if uploaded:
        if uploaded.size > 10 * 1024 * 1024:
            st.error("The file exceeds the 10 MB upload limit.")
        else:
            try:
                if uploaded.name.lower().endswith(".csv"):
                    frame = pd.read_csv(uploaded)
                else:
                    frame = pd.read_json(io.BytesIO(uploaded.getvalue()))
                required = {"id", "category", "question", "answer", "source", "source_url"}
                missing = required - set(frame.columns)
                if missing:
                    st.error(f"Missing required columns: {', '.join(sorted(missing))}")
                else:
                    st.dataframe(frame.head(20), hide_index=True,
                                 alt="Preview of the uploaded dataset")
                    if st.button("Clean and activate dataset",
                                 icon=":material/upload:", type="primary"):
                        cleaned, summary = clean_dataset(frame)
                        if cleaned.empty:
                            st.error("No usable records remain after cleaning.")
                        else:
                            documents = build_documents(cleaned)
                            with st.status("Building embeddings and FAISS index", expanded=True) as status:
                                vectors = embed_texts(
                                    [document["text"] for document in documents],
                                    batch_size=32,
                                )
                                index = build_index(vectors)
                                status.update(label="Custom knowledge base ready",
                                              state="complete")
                            st.session_state.knowledge_store = {
                                "raw": frame,
                                "cleaned": cleaned,
                                "summary": summary,
                                "documents": documents,
                                "index": index,
                                "vectors": vectors,
                                "fingerprint": dataset_fingerprint(
                                    [document["text"] for document in documents]
                                ),
                                "dataset_name": uploaded.name,
                            }
                            st.success(f"Activated {len(cleaned)} records from {uploaded.name}.")
            except Exception as exc:
                st.error(f"Invalid uploaded dataset: {exc}")

col1, col2 = st.columns(2)
with col1:
    if st.button("Restore default dataset",
                 icon=":material/restart_alt:", width="stretch"):
        st.session_state.knowledge_store = initialize_default_store()
        st.success("The default CampusIQ dataset was restored.")
with col2:
    if st.button("Rebuild active index",
                 icon=":material/build:", width="stretch"):
        store = st.session_state.knowledge_store
        documents = store["documents"]
        vectors = embed_texts([document["text"] for document in documents])
        st.session_state.knowledge_store["vectors"] = vectors
        st.session_state.knowledge_store["index"] = build_index(vectors)
        st.success("The active FAISS index was rebuilt.")

st.subheader("Active dataset")
active = st.session_state.knowledge_store
st.caption(active.get("dataset_name", "campusiq_faq_original.csv"))
c1, c2, c3 = st.columns(3)
c1.metric("Records", len(active["cleaned"]), border=True)
c2.metric("Categories", active["cleaned"]["category"].nunique(), border=True)
c3.metric("Chunks", len(active["documents"]), border=True)
