"""Project overview and architecture."""
from __future__ import annotations

import streamlit as st

st.title("About CampusIQ AI", icon=":material/info:")

st.write(
    "CampusIQ AI is a retrieval-augmented generation assistant that answers "
    "fictional university FAQ questions strictly from a supplied dataset."
)

left, right = st.columns(2)
with left:
    st.subheader("How RAG works")
    st.write(
        "A question is converted into a 384-dimensional embedding and compared "
        "with normalized FAQ embeddings in FAISS. The strongest records become "
        "the only context sent to the language model."
    )
    st.subheader("Grounding protections")
    st.markdown(
        "- Relevance threshold before generation\n"
        "- Retrieved context only\n"
        "- Exact fallback sentence when unsupported\n"
        "- Required source IDs and evidence snippets\n"
        "- Evidence verification against retrieved records\n"
        "- Separate handling for provider failures"
    )
with right:
    st.subheader("Technology")
    st.markdown(
        "- Python 3.11\n"
        "- Streamlit\n"
        "- Pandas and NumPy\n"
        "- all-MiniLM-L6-v2\n"
        "- FAISS IndexFlatIP\n"
        "- Groq or Ollama\n"
        "- Scikit-learn TF-IDF\n"
        "- Plotly and Streamlit charts\n"
        "- Pytest"
    )

st.subheader("Architecture")
st.markdown(
    """
```mermaid
flowchart LR
    A[FAQ CSV] --> B[Cleaning]
    B --> C[Document Preparation]
    C --> D[MiniLM Embeddings]
    D --> E[FAISS IndexFlatIP]
    F[Student Question] --> G[Query Embedding]
    G --> H[Semantic Search]
    E --> H
    H --> I[Relevance Check]
    I --> J[Retrieved Context]
    J --> K[Groq GPT-OSS or selected Ollama model]
    K --> L[Evidence Verification]
    L --> M[Grounded Answer and Sources]
```
"""
)

st.subheader("Evaluation methodology")
st.write(
    "The evaluation set contains direct, paraphrased, out-of-dataset, ambiguous, "
    "and prompt-injection questions. Hit Rate@k compares retrieved source IDs with "
    "expected IDs. Answer correctness and refusal behavior require human or live "
    "model review; the dashboard does not fabricate results."
)

st.subheader("Known limitations")
st.markdown(
    "- The demonstration FAQ is fictional and not institutional policy.\n"
    "- Live cloud answers require a Groq API key or a running Ollama server.\n"
    "- Semantic retrieval can miss ambiguous or highly technical language.\n"
    "- Automated evidence checks reduce unsupported output but cannot guarantee correctness."
)

st.subheader("Developer")
st.markdown(
    "**Ghantasala Akhileswar**  \n"
    "B.Tech Computer Science and Engineering  \n"
    "KL University | Batch 2027"
)
