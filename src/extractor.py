"""Unified extractor client for Ollama (fine-tuned GGUF), Gemini, or OpenAI."""

from __future__ import annotations

import time
from typing import Any

import httpx
from pydantic import BaseModel

from src.config import Settings, get_settings
from src.schemas import SYSTEM_PROMPT, parse_and_validate


class ExtractionResult(BaseModel):
    """Structured response from an extraction call."""

    provider: str
    model: str
    raw_output: str
    valid: bool
    payload: dict[str, Any] | None = None
    error: str | None = None
    latency_ms: float


async def _call_ollama(prompt: str, settings: Settings) -> tuple[str, str]:
    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
    body = {
        "model": settings.ollama_model,
        "stream": False,
        "options": {"temperature": 0.0},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(url, json=body)
        resp.raise_for_status()
        data = resp.json()
    return data["message"]["content"], settings.ollama_model


def _call_gemini(prompt: str, settings: Settings) -> tuple[str, str]:
    from google import genai
    from google.genai import types

    if not settings.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is not configured")

    client = genai.Client(api_key=settings.gemini_api_key)
    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,
        ),
    )
    return response.text or "", settings.gemini_model


async def _call_openai(prompt: str, settings: Settings) -> tuple[str, str]:
    from openai import AsyncOpenAI

    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is not configured")

    client = AsyncOpenAI(api_key=settings.openai_api_key)
    resp = await client.chat.completions.create(
        model=settings.openai_model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    return resp.choices[0].message.content or "", settings.openai_model


async def extract_payload(
    prompt: str,
    provider: str | None = None,
    settings: Settings | None = None,
) -> ExtractionResult:
    """Convert natural language into a Pydantic-validated automation JSON payload."""
    cfg = settings or get_settings()
    chosen = (provider or cfg.llm_provider).lower()

    start = time.perf_counter()
    if chosen == "ollama":
        raw_output, model_name = await _call_ollama(prompt, cfg)
    elif chosen == "gemini":
        raw_output, model_name = _call_gemini(prompt, cfg)
    elif chosen == "openai":
        raw_output, model_name = await _call_openai(prompt, cfg)
    else:
        raise ValueError(f"Unsupported provider: {chosen}")
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    validated, err = parse_and_validate(raw_output)
    return ExtractionResult(
        provider=chosen,
        model=model_name,
        raw_output=raw_output,
        valid=validated is not None,
        payload=validated.model_dump() if validated else None,
        error=err,
        latency_ms=latency_ms,
    )
