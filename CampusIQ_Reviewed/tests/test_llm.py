from types import SimpleNamespace

import pytest

import src.llm_service as llm_service


def test_missing_groq_key_is_reported_without_exposing_credentials(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    connected, message = llm_service.test_connection("groq", "openai/gpt-oss-20b")
    assert connected is False
    assert message == "Disconnected: GROQ_API_KEY is not configured."


def test_groq_model_filter_keeps_active_json_text_chat_models():
    models = [
        SimpleNamespace(
            id="openai/gpt-oss-20b",
            active=True,
            supported_features=["json_mode"],
        ),
        SimpleNamespace(
            id="llama-prompt-guard-2-22m",
            active=True,
            supported_features=["json_mode"],
        ),
        SimpleNamespace(
            id="inactive-model",
            active=False,
            supported_features=["json_mode"],
        ),
        SimpleNamespace(
            id="text-without-json",
            active=True,
            supported_features=[],
        ),
    ]

    assert llm_service._eligible_groq_model_ids(models) == ["openai/gpt-oss-20b"]


@pytest.mark.parametrize(
    ("status_code", "code", "message_part"),
    [
        (401, None, "authentication failed"),
        (403, None, "denied access"),
        (404, "model_not_found", "model_not_found"),
        (429, None, "rate limit or usage quota"),
    ],
)
def test_groq_errors_are_sanitized(status_code, code, message_part):
    message = llm_service._groq_status_message(status_code, code)

    assert message_part in message
    assert "gsk_" not in message
