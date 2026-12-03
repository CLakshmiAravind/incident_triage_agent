"""Deterministic unit tests for schemas, dataset integrity, and eval scoring."""

from __future__ import annotations

import json
from pathlib import Path

from evals.run_evals import load_test_ground_truth, score_predictions
from src.schemas import parse_and_validate

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_valid_scale_service_with_code_fences() -> None:
    raw = '```json\n{"action": "scale_service", "service": "auth-service", "environment": "prod", "replicas": 8, "reason": "traffic spike"}\n```'
    parsed, err = parse_and_validate(raw)
    assert err is None
    assert parsed is not None
    assert parsed.action == "scale_service"
    assert parsed.replicas == 8


def test_rejects_out_of_range_and_extra_fields() -> None:
    raw_oob = '{"action": "scale_service", "service": "auth-service", "environment": "prod", "replicas": 999}'
    parsed, err = parse_and_validate(raw_oob)
    assert parsed is None
    assert err is not None and "schema_error" in err

    raw_extra = '{"action": "restart_pod", "service": "search-api", "environment": "dev", "namespace": "core", "force": false, "extra": 1}'
    parsed2, err2 = parse_and_validate(raw_extra)
    assert parsed2 is None
    assert err2 is not None and "schema_error" in err2


def test_rejects_malformed_json() -> None:
    parsed, err = parse_and_validate("Sure! Here is your JSON: {action: scale_service")
    assert parsed is None
    assert err is not None and "json_decode_error" in err


def test_dataset_splits_valid_and_disjoint() -> None:
    seen_prompts: dict[str, str] = {}
    expected_counts = {"train.jsonl": 240, "val.jsonl": 32, "test.jsonl": 48}

    for filename, expected_count in expected_counts.items():
        path = ROOT_DIR / "data" / filename
        assert path.exists(), f"Missing {path}"
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == expected_count

        for line in lines:
            row = json.loads(line)
            msgs = row["messages"]
            user_prompt = next(m["content"] for m in msgs if m["role"] == "user")
            assistant_json = next(m["content"] for m in msgs if m["role"] == "assistant")

            key = user_prompt.strip().lower()
            assert key not in seen_prompts, f"Prompt leaked across splits ({filename} vs {seen_prompts[key]}): {user_prompt}"
            seen_prompts[key] = filename

            parsed, err = parse_and_validate(assistant_json)
            assert err is None, f"Invalid dataset target in {filename}: {err}"
            assert parsed is not None


def test_score_predictions_metrics() -> None:
    gt = load_test_ground_truth(ROOT_DIR / "data" / "test.jsonl")[:2]
    preds = [
        {
            "prompt": gt[0]["prompt"],
            "raw_output": json.dumps(gt[0]["expected"]),
            "latency_ms": 100.0,
        },
        {
            "prompt": gt[1]["prompt"],
            "raw_output": "not valid json",
            "latency_ms": 200.0,
        },
    ]
    metrics = score_predictions("test-model", gt, preds)
    assert metrics.total == 2
    assert metrics.json_parse_rate == 50.0
    assert metrics.schema_valid_rate == 50.0
    assert metrics.exact_match_rate == 50.0
    assert metrics.avg_latency_ms == 150.0
