"""RAG settings page."""
from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv
from pathlib import Path

from src.llm_service import LLMError, list_groq_models, test_connection

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env", override=False)

st.title("Settings", icon=":material/settings:")

settings = st.session_state.settings
provider = st.segmented_control(
    "LLM provider",
    ["groq", "ollama"],
    default=settings["llm_provider"],
)

if provider == "groq":
    if st.button("Refresh Groq model list", icon=":material/refresh:"):
        st.session_state.pop("groq_available_models", None)
        st.session_state.pop("groq_model_list_error", None)

    if (
        "groq_available_models" not in st.session_state
        and "groq_model_list_error" not in st.session_state
    ):
        try:
            st.session_state.groq_available_models = list_groq_models()
        except LLMError as exc:
            st.session_state.groq_model_list_error = str(exc)

    model_error = st.session_state.get("groq_model_list_error")
    if model_error:
        st.error(f"Could not load Groq models: {model_error}")
        model = st.text_input(
            "Groq model ID",
            value=settings["model"],
            help="Model discovery is unavailable. Enter a known model ID, then test access.",
        )
    else:
        available_models = st.session_state.groq_available_models
        configured_model = settings["model"]
        if configured_model not in available_models:
            st.warning(
                "The saved Groq model is not currently available. "
                "Select an active model and save the setting."
            )
        selected_index = (
            available_models.index(configured_model)
            if configured_model in available_models
            else 0
        )
        model = st.selectbox(
            "Groq chat model",
            options=available_models,
            index=selected_index,
            help="Active Groq text chat models that support the app's JSON response format.",
        )
else:
    model = st.text_input(
        "Ollama model",
        value=settings["ollama_model"],
        help="A model available in your local Ollama installation.",
    )

retrieval_method = st.segmented_control(
    "Retrieval method",
    ["semantic", "keyword", "hybrid", "reranked"],
    default=settings["retrieval_method"],
)

c1, c2 = st.columns(2)
with c1:
    top_k = st.slider(
        "Top-k records",
        min_value=1,
        max_value=10,
        value=settings["top_k"],
        help="Number of records retrieved before context construction.",
    )
    threshold = st.slider(
        "Similarity threshold",
        min_value=0.0,
        max_value=1.0,
        value=settings["threshold"],
        step=0.05,
        help="Minimum leading retrieval score required before generation.",
    )
with c2:
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=settings["temperature"],
        step=0.05,
        help="Lower values make responses more deterministic.",
    )
    max_tokens = st.slider(
        "Maximum output tokens",
        min_value=100,
        max_value=1500,
        value=settings["max_tokens"],
        step=50,
        help="Maximum response length requested from the model.",
    )

show_sources = st.toggle("Show sources", value=settings["show_sources"])
show_scores = st.toggle("Show similarity scores", value=settings["show_scores"])
debug_mode = st.toggle(
    "Debug mode",
    value=settings["debug_mode"],
    help="When enabled, retrieval details are visible in supported assistant views.",
)

connection_col, save_col = st.columns(2)
with connection_col:
    if st.button("Test connection", icon=":material/wifi:", width="stretch"):
        selected_provider = provider or settings["llm_provider"]
        selected_model = model or (
            settings["model"]
            if selected_provider == "groq"
            else settings["ollama_model"]
        )
        _, message = test_connection(selected_provider, selected_model)
        st.session_state.llm_connection_status = message
        st.session_state.llm_connection_provider = selected_provider
        st.session_state.llm_connection_model = selected_model
if "llm_connection_status" in st.session_state:
    status = st.session_state.llm_connection_status
    if status.startswith("Connected"):
        st.success(status)
    elif status.startswith("Disconnected"):
        st.error(status)

if st.button("Save settings", icon=":material/save:", type="primary"):
    selected_provider = provider or settings["llm_provider"]
    selected_model = model or (
        settings["model"]
        if selected_provider == "groq"
        else settings["ollama_model"]
    )
    connection_matches_selection = (
        st.session_state.get("llm_connection_status", "").startswith("Connected")
        and st.session_state.get("llm_connection_provider") == selected_provider
        and st.session_state.get("llm_connection_model") == selected_model
    )
    st.session_state.settings.update({
        "llm_provider": selected_provider,
        "model": selected_model if selected_provider == "groq" else settings["model"],
        "ollama_model": selected_model if selected_provider == "ollama" else settings["ollama_model"],
        "retrieval_method": retrieval_method,
        "top_k": top_k,
        "threshold": threshold,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "show_sources": show_sources,
        "show_scores": show_scores,
        "debug_mode": debug_mode,
    })
    if not connection_matches_selection:
        st.session_state.pop("llm_connection_status", None)
        st.session_state.pop("llm_connection_provider", None)
        st.session_state.pop("llm_connection_model", None)
    st.success("Settings saved for this session.")
