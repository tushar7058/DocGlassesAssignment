"""Unit tests for src/inference.py and src/server.py."""

import json
from unittest.mock import MagicMock, patch

import pytest

from src.data_processing import MISSING_FIELD_TEXT, REQUIRED_FIELDS
from src.inference import LocalLLMClient, ensure_loopback_url


def test_ensure_loopback_url_blocks_remote_hosts():
    assert ensure_loopback_url("http://127.0.0.1:8080") == "http://127.0.0.1:8080"
    assert ensure_loopback_url("http://localhost:11434") == "http://localhost:11434"
    with pytest.raises(ValueError, match="non-local"):
        ensure_loopback_url("https://api.openai.com")


def test_local_llm_client_validates_response():
    valid_note = {k: MISSING_FIELD_TEXT for k in REQUIRED_FIELDS}
    valid_note["chief_complaint"] = "Headache for three days."

    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": json.dumps(valid_note)}}]
    }
    mock_resp.raise_for_status.return_value = None

    with patch("src.inference.requests.post", return_value=mock_resp) as mock_post:
        client = LocalLLMClient(base_url="http://127.0.0.1:8080", model="clinical-notes")
        result = client.generate_note("Doctor: What brings you in? Patient: Headache.")

    assert mock_post.called
    assert result["valid_json"] is True
    assert result["note"]["chief_complaint"] == "Headache for three days."
    assert result["endpoint"] == "http://127.0.0.1:8080/v1/chat/completions"
