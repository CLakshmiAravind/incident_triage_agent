"""Evaluate JSON extraction predictions against data/test.jsonl.

Usage:
  # Score prediction files exported from Google Colab or API baselines:
  python evals/run_evals.py --preds Base-Qwen2.5-3B=evals/base_3b_predictions.jsonl \
                            --preds Finetuned-Qwen2.5-3B=evals/finetuned_3b_predictions.jsonl

  # Optionally run a live prompted baseline (gemini / openai / ollama) on data/test.jsonl:
  python evals/run_evals.py --run-baseline gemini --save-baseline evals/gemini_baseline.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.extractor import extract_payload
from src.schemas import parse_and_validate


@dataclass
class EvalMetrics:
    model_label: str
    total: int
    json_parse_rate: float
    schema_valid_rate: float
    action_match_rate: float
    exact_match_rate: float
    avg_latency_ms: float


def load_test_ground_truth(test_path: Path) -> list[dict]:
    """Load test.jsonl records into (prompt, expected_dict) pairs."""
    records = []
    with test_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            msgs = row["messages"]
            user_prompt = next(m["content"] for m in msgs if m["role"] == "user")
            expected = json.loads(next(m["content"] for m in msgs if m["role"] == "assistant"))
            records.append({"prompt": user_prompt, "expected": expected})
    return records


def score_predictions(model_label: str, ground_truth: list[dict], preds: list[dict]) -> EvalMetrics:
    """Compute strict parsing, schema validity, action match, and exact match metrics."""
    pred_by_prompt = {p["prompt"]: p for p in preds}
    total = len(ground_truth)
    json_ok = 0
    schema_ok = 0
    action_ok = 0
    exact_ok = 0
    latencies: list[float] = []

    for item in ground_truth:
        pred = pred_by_prompt.get(item["prompt"])
        if not pred:
            continue

        raw_output = pred.get("raw_output", "")
        if pred.get("latency_ms") is not None:
            latencies.append(float(pred["latency_ms"]))

        # Check raw JSON parseability
        try:
            from src.schemas import extract_json_text

            json.loads(extract_json_text(raw_output))
            json_ok += 1
        except Exception:
            pass

        validated, _ = parse_and_validate(raw_output)
        if validated is not None:
            schema_ok += 1
            pred_dict = validated.model_dump()
            expected = item["expected"]
            if pred_dict.get("action") == expected.get("action"):
                action_ok += 1
            if pred_dict == expected:
                exact_ok += 1

    denom = max(total, 1)
    avg_lat = round(sum(latencies) / len(latencies), 1) if latencies else 0.0
    return EvalMetrics(
        model_label=model_label,
        total=total,
        json_parse_rate=round(100.0 * json_ok / denom, 1),
        schema_valid_rate=round(100.0 * schema_ok / denom, 1),
        action_match_rate=round(100.0 * action_ok / denom, 1),
        exact_match_rate=round(100.0 * exact_ok / denom, 1),
        avg_latency_ms=avg_lat,
    )


async def run_live_baseline(provider: str, ground_truth: list[dict], out_path: Path | None) -> list[dict]:
    """Run a live prompted LLM baseline over test.jsonl."""
    results: list[dict] = []
    for idx, item in enumerate(ground_truth, start=1):
        res = await extract_payload(item["prompt"], provider=provider)
        results.append(
            {
                "prompt": item["prompt"],
                "raw_output": res.raw_output,
                "latency_ms": res.latency_ms,
            }
        )
        print(f"[{idx}/{len(ground_truth)}] valid={res.valid} latency={res.latency_ms}ms")

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Saved baseline predictions -> {out_path}")
    return results


def print_markdown_table(metrics_list: list[EvalMetrics]) -> None:
    """Print a GitHub-flavored Markdown comparison table."""
    print("\n| Model | JSON Parse % | Schema Valid % | Action Match % | Exact Match % | Avg Latency (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for m in metrics_list:
        print(
            f"| {m.model_label} | {m.json_parse_rate}% | {m.schema_valid_rate}% | "
            f"{m.action_match_rate}% | {m.exact_match_rate}% | {m.avg_latency_ms} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate JSON extraction models on data/test.jsonl")
    parser.add_argument("--test-file", type=Path, default=ROOT_DIR / "data" / "test.jsonl")
    parser.add_argument(
        "--preds",
        action="append",
        default=[],
        help="Label=path_to_predictions.jsonl (can be passed multiple times)",
    )
    parser.add_argument("--run-baseline", choices=["ollama", "gemini", "openai"], default=None)
    parser.add_argument("--save-baseline", type=Path, default=None)
    args = parser.parse_args()

    gt = load_test_ground_truth(args.test_file)
    all_metrics: list[EvalMetrics] = []

    for spec in args.preds:
        if "=" not in spec:
            raise ValueError(f"--preds must be Label=path, got: {spec}")
        label, path_str = spec.split("=", 1)
        pred_path = Path(path_str)
        preds = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        all_metrics.append(score_predictions(label, gt, preds))

    if args.run_baseline:
        preds = asyncio.run(run_live_baseline(args.run_baseline, gt, args.save_baseline))
        all_metrics.append(score_predictions(f"Prompted-{args.run_baseline}", gt, preds))

    if not all_metrics:
        print("No --preds or --run-baseline provided. Loaded", len(gt), "test examples.")
        return

    print_markdown_table(all_metrics)


if __name__ == "__main__":
    main()
