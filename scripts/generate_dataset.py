"""Generate a curated, Pydantic-validated JSONL dataset for QLoRA fine-tuning.

Outputs ChatML `messages` format:
  - data/train.jsonl (240 examples)
  - data/val.jsonl   (32 examples)
  - data/test.jsonl  (48 examples)
  - data/system_prompt.txt
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.schemas import (
    CreateIncidentAction,
    PAYLOAD_ADAPTER,
    RestartPodAction,
    SYSTEM_PROMPT,
    ScaleServiceAction,
    ToggleFeatureFlagAction,
)

SERVICES = [
    ("auth-service", ["auth", "auth service", "authentication", "auth-svc"]),
    ("payment-gateway", ["payments", "payment gateway", "checkout-pay", "payment-svc"]),
    ("order-processor", ["orders", "order processor", "order-worker", "orders-svc"]),
    ("search-api", ["search", "search api", "search-service"]),
    ("user-profile", ["user profile", "profile-svc", "users api"]),
    ("billing-worker", ["billing", "billing worker", "invoicing-svc"]),
    ("notification-svc", ["notifications", "notif service", "email-worker"]),
    ("inventory-api", ["inventory", "stock-api", "inventory service"]),
]

ENVS = [
    ("prod", ["prod", "production", "live"]),
    ("staging", ["staging", "stage", "stg", "pre-prod"]),
    ("dev", ["dev", "development", "sandbox"]),
]

NAMESPACES = ["default", "core", "payments", "infra", "observability"]

FLAGS = [
    ("new_checkout_flow", ["new checkout flow", "new_checkout_flow", "v2 checkout"]),
    ("dark_mode_ui", ["dark mode", "dark_mode_ui", "dark theme"]),
    ("ai_search_rerank", ["ai search rerank", "ai_search_rerank", "semantic reranker"]),
    ("strict_rate_limit", ["strict rate limit", "strict_rate_limit", "hard rate limiting"]),
    ("async_webhooks", ["async webhooks", "async_webhooks", "background webhooks"]),
]

TEAMS = [
    ("platform", ["platform", "infra", "sre", "platform team"]),
    ("backend", ["backend", "api team", "backend eng"]),
    ("database", ["database", "dba", "db team", "postgres team"]),
    ("security", ["security", "secops", "appsec"]),
    ("networking", ["networking", "netops", "dns/ingress team"]),
]

SEVERITIES = [
    ("sev1", ["sev1", "p1", "critical", "emergency"]),
    ("sev2", ["sev2", "p2", "high", "major"]),
    ("sev3", ["sev3", "p3", "medium", "moderate"]),
    ("sev4", ["sev4", "p4", "low", "minor"]),
]


def _build_scale_examples(rng: random.Random, count: int) -> list[dict]:
    templates = [
        "Scale {svc_alias} in {env_alias} to {replicas} replicas{reason_clause}",
        "Bump {svc_alias} up to {replicas} pods on {env_alias}{reason_clause}",
        "Need {replicas} instances of {svc_alias} running in {env_alias}{reason_clause}",
        "Hey can we set {svc_alias} replica count to {replicas} for {env_alias}?{reason_clause}",
        "Resize {env_alias} {svc_alias} deployment to {replicas} replicas{reason_clause}",
    ]
    reasons = [
        None,
        "traffic spike",
        "load test",
        "black friday prep",
        "high cpu",
        "post-incident recovery",
    ]
    items = []
    for _ in range(count):
        svc, svc_aliases = rng.choice(SERVICES)
        env, env_aliases = rng.choice(ENVS)
        replicas = rng.randint(1, 30)
        reason = rng.choice(reasons)
        reason_clause = f" because of {reason}" if reason else ""
        prompt = rng.choice(templates).format(
            svc_alias=rng.choice(svc_aliases),
            env_alias=rng.choice(env_aliases),
            replicas=replicas,
            reason_clause=reason_clause,
        )
        payload = ScaleServiceAction(
            action="scale_service",
            service=svc,
            environment=env,
            replicas=replicas,
            reason=reason,
        )
        items.append({"prompt": prompt, "payload": payload.model_dump()})
    return items


def _build_restart_examples(rng: random.Random, count: int) -> list[dict]:
    templates = [
        "Restart {svc_alias} pod in {env_alias} namespace {ns}{force_clause}",
        "Bounce {svc_alias} on {env_alias} ({ns} ns){force_clause}",
        "Rolling restart {svc_alias} in {env_alias}, namespace={ns}{force_clause}",
        "Kick the {svc_alias} pods in {env_alias} under {ns}{force_clause}",
    ]
    items = []
    for _ in range(count):
        svc, svc_aliases = rng.choice(SERVICES)
        env, env_aliases = rng.choice(ENVS)
        ns = rng.choice(NAMESPACES)
        force = rng.choice([True, False, False])
        force_clause = rng.choice([" --force", " forcefully", " immediately with force"]) if force else ""
        prompt = rng.choice(templates).format(
            svc_alias=rng.choice(svc_aliases),
            env_alias=rng.choice(env_aliases),
            ns=ns,
            force_clause=force_clause,
        )
        payload = RestartPodAction(
            action="restart_pod",
            service=svc,
            environment=env,
            namespace=ns,
            force=force,
        )
        items.append({"prompt": prompt, "payload": payload.model_dump()})
    return items


def _build_incident_examples(rng: random.Random, count: int) -> list[dict]:
    issues = [
        "502 errors spiking",
        "Redis connection pool exhausted",
        "OOMKill loop on worker pods",
        "TLS certificate expiring soon",
        "Elevated p99 latency over 3s",
        "Database deadlock on checkout",
        "Webhook delivery queue backed up",
        "DNS resolution intermittent failure",
    ]
    templates = [
        "Open a {sev_alias} incident for {svc_alias}: {issue}. Assign to {team_alias}.",
        "Page {team_alias} ({sev_alias}) - {svc_alias} has {issue}",
        "Create {sev_alias} ticket on {svc_alias} for {team_alias}: {issue}",
        "Log {sev_alias} alert: {issue} in {svc_alias}, route to {team_alias}",
    ]
    items = []
    for _ in range(count):
        svc, svc_aliases = rng.choice(SERVICES)
        sev, sev_aliases = rng.choice(SEVERITIES)
        team, team_aliases = rng.choice(TEAMS)
        issue = rng.choice(issues)
        prompt = rng.choice(templates).format(
            sev_alias=rng.choice(sev_aliases),
            svc_alias=rng.choice(svc_aliases),
            issue=issue,
            team_alias=rng.choice(team_aliases),
        )
        payload = CreateIncidentAction(
            action="create_incident",
            title=f"{svc}: {issue}",
            severity=sev,
            service=svc,
            assignee_team=team,
        )
        items.append({"prompt": prompt, "payload": payload.model_dump()})
    return items


def _build_flag_examples(rng: random.Random, count: int) -> list[dict]:
    templates_on = [
        "Enable {flag_alias} in {env_alias} at {pct}% rollout",
        "Turn on {flag_alias} for {env_alias} ({pct}%)",
        "Roll out {flag_alias} to {pct}% of {env_alias}",
    ]
    templates_off = [
        "Disable {flag_alias} in {env_alias}",
        "Turn off {flag_alias} on {env_alias} immediately",
        "Kill switch: turn off {flag_alias} in {env_alias}",
    ]
    items = []
    for _ in range(count):
        flag, flag_aliases = rng.choice(FLAGS)
        env, env_aliases = rng.choice(ENVS)
        enabled = rng.choice([True, True, False])
        if enabled:
            pct = rng.choice([10, 25, 50, 75, 100])
            prompt = rng.choice(templates_on).format(
                flag_alias=rng.choice(flag_aliases),
                env_alias=rng.choice(env_aliases),
                pct=pct,
            )
        else:
            pct = 0
            prompt = rng.choice(templates_off).format(
                flag_alias=rng.choice(flag_aliases),
                env_alias=rng.choice(env_aliases),
            )
        payload = ToggleFeatureFlagAction(
            action="toggle_feature_flag",
            flag_name=flag,
            enabled=enabled,
            environment=env,
            rollout_percent=pct,
        )
        items.append({"prompt": prompt, "payload": payload.model_dump()})
    return items


def _to_chatml_record(item: dict) -> dict:
    # Validate round-trip before writing
    validated = PAYLOAD_ADAPTER.validate_python(item["payload"])
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": item["prompt"]},
            {"role": "assistant", "content": validated.model_dump_json()},
        ]
    }


def main() -> None:
    rng = random.Random(42)

    # Generate extra pool to deduplicate prompts cleanly
    raw_pool = (
        _build_scale_examples(rng, 140)
        + _build_restart_examples(rng, 140)
        + _build_incident_examples(rng, 140)
        + _build_flag_examples(rng, 140)
    )

    seen_prompts: set[str] = set()
    unique_items: list[dict] = []
    for item in raw_pool:
        key = item["prompt"].strip().lower()
        if key not in seen_prompts:
            seen_prompts.add(key)
            unique_items.append(item)

    rng.shuffle(unique_items)
    records = [_to_chatml_record(x) for x in unique_items[:320]]

    train_records = records[:240]
    val_records = records[240:272]
    test_records = records[272:320]

    data_dir = ROOT_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    for filename, split in [
        ("train.jsonl", train_records),
        ("val.jsonl", val_records),
        ("test.jsonl", test_records),
    ]:
        out_path = data_dir / filename
        with out_path.open("w", encoding="utf-8") as f:
            for rec in split:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Wrote {len(split)} records -> {out_path}")

    (data_dir / "system_prompt.txt").write_text(SYSTEM_PROMPT + "\n", encoding="utf-8")
    print(f"Wrote system prompt -> {data_dir / 'system_prompt.txt'}")


if __name__ == "__main__":
    main()
