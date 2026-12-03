"""FastAPI service for natural-language to strict JSON API extraction."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.extractor import ExtractionResult, extract_payload

app = FastAPI(
    title="03 — QLoRA JSON Extractor",
    description="Convert natural language ops requests into strict Pydantic-validated JSON payloads.",
    version="0.1.0",
)


class ExtractRequest(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=500)
    provider: str | None = Field(default=None, description="Optional override: ollama | gemini | openai")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/extract", response_model=ExtractionResult)
async def extract(req: ExtractRequest) -> ExtractionResult:
    try:
        return await extract_payload(req.prompt, provider=req.provider)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM backend error: {exc}") from exc
