"""Quick CLI for testing natural-language to JSON extraction."""

from __future__ import annotations

import argparse
import asyncio
import json

from src.extractor import extract_payload


async def _run(prompt: str, provider: str | None) -> None:
    result = await extract_payload(prompt, provider=provider)
    print(json.dumps(result.model_dump(), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract strict JSON payload from natural language.")
    parser.add_argument("prompt", help="Natural language ops request")
    parser.add_argument("--provider", default=None, choices=["ollama", "gemini", "openai"])
    args = parser.parse_args()
    asyncio.run(_run(args.prompt, args.provider))


if __name__ == "__main__":
    main()
