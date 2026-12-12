"""CampusIQ AI - main Streamlit entry point."""
from __future__ import annotations

import streamlit as st
from config import get_settings

default_settings = get_settings()

st.set_page_config(
    page_title="CampusIQ AI",
    page_icon=":material/school:",
    layout="wide",
)

for key, value in {
    "settings": {
        "llm_provider": "groq",
        "model": default_settings.groq_model,
        "ollama_model": default_settings.ollama_model,
        "retrieval_method": "semantic",
        "top_k": 5,
        "threshold": 0.35,
        "temperature": 0.1,
        "max_tokens": 700,
        "show_sources": True,
        "show_scores": True,
        "debug_mode": False,
    },
    "messages": [],
}.items():
    st.session_state.setdefault(key, value)

pages = [
    st.Page("app_pages/assistant.py", title="AI Assistant", icon=":material/chat:", help="Ask grounded questions and review verified sources."),
    st.Page("app_pages/dataset_explorer.py", title="Dataset Explorer", icon=":material/database:", help="Inspect the cleaned dataset and preprocessing statistics."),
    st.Page("app_pages/knowledge_base.py", title="Knowledge Base", icon=":material/library_books:", help="Upload, validate, clean, and switch datasets."),
    st.Page("app_pages/evaluation_dashboard.py", title="Evaluation Dashboard", icon=":material/analytics:", help="Run and review retrieval and grounding evaluation."),
    st.Page("app_pages/settings.py", title="Settings", icon=":material/settings:", help="Configure retrieval and generation options."),
    st.Page("app_pages/about.py", title="About Project", icon=":material/info:", help="Architecture, limitations, and project information."),
]

page = st.navigation(pages, position="sidebar")
page.run()
