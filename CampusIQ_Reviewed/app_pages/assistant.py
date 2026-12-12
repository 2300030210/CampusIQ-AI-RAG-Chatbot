"""AI Assistant page."""
from __future__ import annotations

import json
import os
import time
import uuid

import streamlit as st

from src.app_state import initialize_default_store
from src.rag_pipeline import run_rag

st.title("CampusIQ AI", icon=":material/school:")
st.caption("Grounded answers for university information")

try:
    if "knowledge_store" not in st.session_state:
        st.session_state.knowledge_store = initialize_default_store()
    store = st.session_state.knowledge_store
except Exception as exc:
    st.error(f"The knowledge store could not be initialized: {exc}")
    st.stop()

top = st.container(horizontal=True)
with top:
    st.badge("Grounded RAG", icon=":material/verified:", color="green")
    st.badge(store["cleaned"]["category"].nunique().__str__() + " categories", icon=":material/category:", color="blue")

if not st.session_state.messages:
    st.info("Ask about admissions, fees, hostels, examinations, scholarships, and other fictional CampusIQ university topics.")
    suggestions = {
        "What documents are required for admission?",
        "What is the minimum attendance requirement?",
        "How can a student request hostel accommodation?",
    }
    selected = st.pills("Suggested questions", sorted(suggestions), selection_mode="single")
else:
    selected = None

for message_index, message in enumerate(st.session_state.messages):
    if "id" not in message:
        message["id"] = f"message_{message_index}_{uuid.uuid4().hex[:8]}"
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("metadata"):
            metadata = message["metadata"]
            if metadata.get("retrieved"):
                with st.expander(
                    "View Sources",
                    icon=":material/source:",
                    on_change="rerun",
                    key=f"sources_{message['id']}",
                ):
                    for document in metadata["retrieved"]:
                        st.markdown(
                            f"**{document['record_id']}** · {document['category']} · "
                            f"Score: {document.get('score', 0.0):.4f}"
                        )
                        st.markdown(document["text"])
            if metadata.get("supported"):
                st.caption(
                    f"{len(metadata.get('source_ids', []))} verified source(s) · "
                    f"Retrieval {metadata['retrieval_ms']:.0f} ms · "
                    f"Generation {metadata['generation_ms']:.0f} ms · "
                    f"Total {metadata['total_ms']:.0f} ms · "
                    f"Model: {metadata['model']}"
                )

prompt = st.chat_input("Ask a question about the university", submit_mode="disable")
if selected and not prompt:
    prompt = selected

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        assistant_id = f"response_{uuid.uuid4().hex}"
        with st.status(":shimmer[Retrieving evidence]", type="compact") as status:
            settings = st.session_state.settings
            result = run_rag(
                prompt,
                store["index"],
                store["documents"],
                provider=settings["llm_provider"],
                model=(
                    settings["model"]
                    if settings["llm_provider"] == "groq"
                    else settings["ollama_model"]
                ),
                retrieval_method=settings["retrieval_method"],
                top_k=settings["top_k"],
                threshold=settings["threshold"],
                temperature=settings["temperature"],
                max_tokens=settings["max_tokens"],
            )
            if result["technical_error"]:
                status.update(label="Evidence check failed", state="error")
            elif not result["supported"]:
                status.update(label="Insufficient evidence", state="complete")
            else:
                status.update(label="Evidence checked", state="complete")

        st.markdown(result["answer"])
        if result["technical_error"]:
            st.warning(result["technical_error"])

        if result["retrieved"]:
            with st.expander(
                "View Sources",
                icon=":material/source:",
                on_change="rerun",
                key=f"sources_{assistant_id}",
            ):
                if result["retrieved"]:
                    for document in result["retrieved"]:
                        score = document.get("score", 0.0)
                        st.markdown(
                            f"**{document['record_id']}** · {document['category']} · "
                            f"Similarity: {score:.4f}"
                        )
                        st.markdown(document["text"])
        if result["supported"]:
            st.caption(
                f"Verified sources: {', '.join(result['source_ids'])} · "
                f"Retrieval {result['retrieval_ms']:.0f} ms · "
                f"Generation {result['generation_ms']:.0f} ms · "
                f"Total {result['total_ms']:.0f} ms · "
                f"Model: {result['model']}"
            )

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "metadata": result,
        "id": assistant_id,
    })

toolbar = st.container(horizontal=True, horizontal_alignment="right")
with toolbar:
    if st.button("Clear conversation", icon=":material/delete:", key="clear_chat"):
        st.session_state.messages = []
        st.rerun()
    if st.session_state.messages:
        conversation = "\n\n".join(
            f"{message['role'].upper()}: {message['content']}"
            for message in st.session_state.messages
        )
        st.download_button(
            "Download conversation",
            conversation,
            "campusiq_conversation.txt",
            "text/plain",
            icon=":material/download:",
            width="content",
        )
