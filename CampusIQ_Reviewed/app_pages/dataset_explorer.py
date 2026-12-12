"""Dataset Explorer dashboard."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.app_state import initialize_default_store

st.title("Dataset Explorer", icon=":material/database:")

try:
    if "knowledge_store" not in st.session_state:
        st.session_state.knowledge_store = initialize_default_store()
    store = st.session_state.knowledge_store
except Exception as exc:
    st.error(f"Dataset unavailable: {exc}")
    st.stop()

cleaned = store["cleaned"]
summary = store["summary"]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Original records", summary["original_count"], border=True)
col2.metric("Cleaned records", summary["cleaned_count"], border=True)
col3.metric("Categories", summary["category_count"], border=True)
col4.metric("Duplicates removed", summary["duplicate_records_removed"], border=True)

category = st.selectbox(
    "Category",
    ["All categories", *sorted(cleaned["category"].unique())],
)
search = st.text_input("Search questions or answers", type="search")

filtered = cleaned.copy()
if category != "All categories":
    filtered = filtered[filtered["category"].eq(category)]
if search:
    needle = search.casefold()
    filtered = filtered[
        filtered["question"].str.casefold().str.contains(needle, regex=False)
        | filtered["answer"].str.casefold().str.contains(needle, regex=False)
    ]

chart_col, length_col = st.columns(2)
with chart_col:
    with st.container(border=True):
        st.subheader("Category distribution")
        category_df = cleaned["category"].value_counts().rename_axis("category").reset_index(name="records")
        st.bar_chart(category_df, x="category", y="records", horizontal=True,
                     alt="FAQ record count by category")
with length_col:
    with st.container(border=True):
        st.subheader("Text length")
        length_df = pd.DataFrame({
            "Question length": cleaned["question"].str.len(),
            "Answer length": cleaned["answer"].str.len(),
        })
        st.scatter_chart(
            length_df,
            x="Question length",
            y="Answer length",
            alt="Relationship between question and answer lengths",
        )

st.subheader("Dataset preview")
st.dataframe(filtered, hide_index=True, alt="Cleaned university FAQ records")
st.download_button(
    "Download cleaned CSV",
    cleaned.to_csv(index=False).encode("utf-8"),
    "campusiq_faq_cleaned.csv",
    "text/csv",
    icon=":material/download:",
)
