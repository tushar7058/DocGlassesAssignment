"""Local-only inference client for llama.cpp / Ollama OpenAI-compatible endpoints."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

import requests

from src.data_processing import build_messages
from src.evaluation import validate_clinical_note_json

ALLOWED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def ensure_loopback_url(url: str) -> str:
    """Reject non-loopback endpoints so clinical text never leaves localhost."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in ALLOWED_LOCAL_HOSTS:
        raise ValueError(
            f"Refusing non-local endpoint {url!r}; host must be one of {sorted(ALLOWED_LOCAL_HOSTS)}."
        )
    return url


class LocalLLMClient:
    """Client for a local llama-server or Ollama OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        model: str = "clinical-notes",
        timeout_seconds: int = 120,
    ) -> None:
        self.base_url = ensure_loopback_url(base_url).rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def generate_note(
        self,
        dialogue: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> dict[str, Any]:
        """Send a dialogue to the local server and validate the 5-field JSON response."""
        endpoint = f"{self.base_url}/v1/chat/completions"
        payload = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": build_messages(dialogue),
        }
        response = requests.post(
            endpoint,
            json=payload,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        raw_content = data["choices"][0]["message"]["content"].strip()
        is_valid, parsed, error_reason = validate_clinical_note_json(raw_content)
        return {
            "valid_json": is_valid,
            "note": parsed,
            "error_reason": error_reason,
            "raw_output": raw_content,
            "endpoint": endpoint,
        }
