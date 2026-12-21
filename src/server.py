"""Loopback-only FastAPI server wrapping the local llama.cpp / Ollama backend."""

from __future__ import annotations

import os
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.inference import LocalLLMClient

app = FastAPI(
    title="DocGlasses Local Clinical Note API",
    description="Local-only prototype wrapper around llama.cpp / Ollama (127.0.0.1).",
    version="0.1.0",
)


class GenerateRequest(BaseModel):
    dialogue: str = Field(..., min_length=1, description="Doctor-patient conversation")
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(512, ge=32, le=2048)


def get_client() -> LocalLLMClient:
    backend_url = os.getenv("LOCAL_LLM_URL", "http://127.0.0.1:8080")
    model_name = os.getenv("LOCAL_LLM_MODEL", "clinical-notes")
    return LocalLLMClient(base_url=backend_url, model=model_name)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "host_policy": "loopback-only"}


@app.post("/generate")
def generate(req: GenerateRequest) -> dict[str, Any]:
    client = get_client()
    try:
        return client.generate_note(
            dialogue=req.dialogue,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Local backend error: {exc}") from exc


def run_server(port: int = 8000) -> None:
    """Bind strictly to 127.0.0.1 for local-only demonstration."""
    uvicorn.run(app, host="127.0.0.1", port=port)


if __name__ == "__main__":
    run_server()
