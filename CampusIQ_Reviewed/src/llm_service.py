"""Groq and Ollama LLM provider integration."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env", override=False)


class LLMError(RuntimeError):
    pass


def _groq_status_message(status_code: int | None, code: str | None = None) -> str:
    if status_code == 400:
        if code == "json_validate_failed":
            return "Groq returned HTTP 400 (json_validate_failed): the model did not produce valid JSON. Retry or select an active JSON-capable model."
        return "Groq rejected the request (HTTP 400). Check that the selected model supports JSON chat completions."
    if status_code == 401:
        return "Groq authentication failed (HTTP 401). Verify GROQ_API_KEY in .env and restart the app."
    if status_code == 403:
        return "Groq denied access (HTTP 403). This key or account may not have permission for the selected model."
    if status_code == 404:
        if code == "model_not_found":
            return "Groq could not access the selected model (HTTP 404, model_not_found). Refresh the model list and choose an active model."
        return "Groq returned HTTP 404. Verify the API endpoint and selected model."
    if status_code == 429:
        return "Groq rate limit or usage quota reached (HTTP 429). Wait and retry, or check the account quota."
    if status_code is not None and status_code >= 500:
        return f"Groq service error (HTTP {status_code}). Retry later."
    if status_code is not None:
        return f"Groq request failed (HTTP {status_code})."
    return "Groq request failed without an HTTP status."


def _groq_error_message(exc: Exception) -> str:
    from groq import APIConnectionError, APITimeoutError, APIStatusError

    if isinstance(exc, APITimeoutError):
        return "Groq request timed out. Check the network and retry."
    if isinstance(exc, APIConnectionError):
        return "Could not reach Groq. Check the network, DNS, firewall, or proxy settings."
    if isinstance(exc, APIStatusError):
        body = getattr(exc, "body", None)
        error = body.get("error", body) if isinstance(body, dict) else {}
        code = error.get("code") if isinstance(error, dict) else None
        safe_code = code if isinstance(code, str) and re.fullmatch(r"[a-z0-9_]+", code) else None
        return _groq_status_message(getattr(exc, "status_code", None), safe_code)
    return "Groq request failed. Check the provider configuration and retry."


def _ollama_error_message(exc: requests.RequestException) -> str:
    if isinstance(exc, requests.Timeout):
        return "Ollama request timed out. Check the local server and retry."
    if isinstance(exc, requests.ConnectionError):
        return "Could not reach Ollama. Start Ollama and verify OLLAMA_BASE_URL."
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        status_code = exc.response.status_code
        if status_code == 404:
            return "Ollama returned HTTP 404. Confirm the selected model is installed with `ollama pull <model>`."
        return f"Ollama returned HTTP {status_code}. Check the local server and model configuration."
    return "Ollama request failed. Check the local server and retry."


def _eligible_groq_model_ids(models: list[Any]) -> list[str]:
    excluded_terms = ("embed", "guard", "moderation", "speech", "transcription", "whisper")
    eligible: set[str] = set()
    for model in models:
        model_id = getattr(model, "id", "")
        if not isinstance(model_id, str) or not model_id:
            continue
        if getattr(model, "active", False) is not True:
            continue
        if any(term in model_id.lower() for term in excluded_terms):
            continue
        modalities = getattr(model, "input_modalities", None) or getattr(model, "modalities", None)
        if modalities and "text" not in {str(item).lower() for item in modalities}:
            continue
        features = (
            getattr(model, "supported_features", None)
            or getattr(model, "features", None)
            or []
        )
        if "json_mode" in {str(item).lower() for item in features}:
            eligible.add(model_id)
    return sorted(eligible)


def list_groq_models(timeout: int = 15) -> list[str]:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise LLMError("GROQ_API_KEY is not configured.")
    from groq import APIConnectionError, APIStatusError, APITimeoutError, Groq

    try:
        response = Groq(api_key=api_key, timeout=timeout).models.list()
    except (APITimeoutError, APIConnectionError, APIStatusError) as exc:
        raise LLMError(_groq_error_message(exc)) from exc
    models = _eligible_groq_model_ids(response.data)
    if not models:
        raise LLMError("Groq returned no active text chat models that support JSON mode.")
    return models


def test_connection(provider: str, model: str, timeout: int = 15) -> tuple[bool, str]:
    if provider.lower() == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        try:
            response = requests.get(f"{base_url}/api/tags", timeout=timeout)
            response.raise_for_status()
            try:
                payload = response.json()
                if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
                    return False, "Ollama returned invalid model metadata."
                available = {
                    str(item.get("name", ""))
                    for item in payload["models"]
                    if isinstance(item, dict)
                }
            except ValueError:
                return False, "Ollama returned invalid model metadata."
            if model not in available:
                return False, (
                    "Ollama is reachable, but the selected model is not installed. "
                    f"Run `ollama pull {model}`."
                )
            return True, "Connected to Ollama."
        except requests.RequestException as exc:
            return False, _ollama_error_message(exc)

    if provider.lower() != "groq":
        return False, f"Disconnected: unsupported LLM provider '{provider}'."
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return False, "Disconnected: GROQ_API_KEY is not configured."
    from groq import APIConnectionError, APIStatusError, APITimeoutError, Groq

    try:
        client = Groq(api_key=api_key, timeout=timeout)
        response = client.chat.completions.create(
            model=model,
            temperature=0.0,
            max_tokens=256,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Return a JSON object with one field named status and the value "
                        "connected. Do not include any other text."
                    ),
                },
            ],
        )
        content = response.choices[0].message.content or ""
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            return False, "Groq returned an invalid connection-test response."
        if not isinstance(payload, dict) or payload.get("status") != "connected":
            return False, "Groq returned an unexpected connection-test response."
        return True, "Connected to Groq."
    except (APITimeoutError, APIConnectionError, APIStatusError) as exc:
        return False, _groq_error_message(exc)


def generate_answer(provider: str, model: str, system_prompt: str, user_prompt: str,
                    temperature: float = 0.1, max_tokens: int = 700,
                    timeout: int = 30) -> tuple[str, dict]:
    started = time.perf_counter()
    from groq import APIConnectionError, APIStatusError, APITimeoutError

    try:
        if provider.lower() == "groq":
            api_key = os.getenv("GROQ_API_KEY", "").strip()
            if not api_key:
                raise LLMError("GROQ_API_KEY is not configured.")
            from groq import Groq

            client = Groq(api_key=api_key, timeout=timeout)
            response = client.chat.completions.create(
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content or ""
            usage = {
                "prompt_tokens": getattr(response.usage, "prompt_tokens", None),
                "completion_tokens": getattr(response.usage, "completion_tokens", None),
                "total_tokens": getattr(response.usage, "total_tokens", None),
            }
        elif provider.lower() == "ollama":
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
            try:
                response = requests.post(
                    f"{base_url}/api/chat",
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "stream": False,
                        "format": "json",
                        "options": {"temperature": temperature, "num_predict": max_tokens},
                    },
                    timeout=timeout,
                )
                response.raise_for_status()
            except requests.RequestException as exc:
                raise LLMError(_ollama_error_message(exc)) from exc
            payload = response.json()
            content = payload["message"]["content"]
            usage = {
                "prompt_tokens": payload.get("prompt_eval_count"),
                "completion_tokens": payload.get("eval_count"),
                "total_tokens": (
                    (payload.get("prompt_eval_count") or 0)
                    + (payload.get("eval_count") or 0)
                ),
            }
        else:
            raise LLMError(f"Unsupported LLM provider: {provider}")
    except LLMError:
        raise
    except (APITimeoutError, APIConnectionError, APIStatusError) as exc:
        raise LLMError(_groq_error_message(exc)) from exc
    latency_ms = (time.perf_counter() - started) * 1000
    return content, {**usage, "latency_ms": latency_ms}
