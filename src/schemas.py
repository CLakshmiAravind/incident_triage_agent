"""Strict Pydantic schemas for DevOps / IT Automation JSON API payloads."""

from __future__ import annotations

import json
import re
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError


Environment = Literal["dev", "staging", "prod"]
Severity = Literal["sev1", "sev2", "sev3", "sev4"]
Team = Literal["platform", "backend", "database", "security", "networking"]


class ScaleServiceAction(BaseModel):
    """Scale a service's replica count in a target environment."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["scale_service"]
    service: str = Field(..., min_length=2, max_length=64, description="Normalized kebab-case service name")
    environment: Environment
    replicas: int = Field(..., ge=1, le=50, description="Target replica count (1-50)")
    reason: str | None = Field(default=None, max_length=120)


class RestartPodAction(BaseModel):
    """Restart a Kubernetes pod/service in a given namespace."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["restart_pod"]
    service: str = Field(..., min_length=2, max_length=64)
    environment: Environment
    namespace: str = Field(default="default", min_length=1, max_length=64)
    force: bool = False


class CreateIncidentAction(BaseModel):
    """Create an incident ticket and route it to an engineering team."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["create_incident"]
    title: str = Field(..., min_length=4, max_length=140)
    severity: Severity
    service: str = Field(..., min_length=2, max_length=64)
    assignee_team: Team


class ToggleFeatureFlagAction(BaseModel):
    """Enable, disable, or set rollout percentage for a feature flag."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["toggle_feature_flag"]
    flag_name: str = Field(..., min_length=2, max_length=64, description="Normalized snake_case flag name")
    enabled: bool
    environment: Environment
    rollout_percent: int = Field(default=100, ge=0, le=100)


AutomationPayload = Annotated[
    Union[
        ScaleServiceAction,
        RestartPodAction,
        CreateIncidentAction,
        ToggleFeatureFlagAction,
    ],
    Field(discriminator="action"),
]

PAYLOAD_ADAPTER = TypeAdapter(AutomationPayload)

SYSTEM_PROMPT = (
    "You are an infrastructure automation API translator. "
    "Convert the user's natural language request into a single strict JSON object matching one of these actions: "
    "scale_service, restart_pod, create_incident, toggle_feature_flag. "
    "Normalize environment to dev|staging|prod, severity to sev1|sev2|sev3|sev4, "
    "and assignee_team to platform|backend|database|security|networking. "
    "Output ONLY valid JSON with no markdown, no code fences, and no explanation."
)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def extract_json_text(raw_text: str) -> str:
    """Strip optional markdown code fences or surrounding whitespace from model output."""
    text = raw_text.strip()
    match = _CODE_FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return text


def parse_and_validate(raw_text: str) -> tuple[AutomationPayload | None, str | None]:
    """Parse raw model output as JSON and validate against AutomationPayload.

    Returns:
        (validated_model, error_message)
    """
    cleaned = extract_json_text(raw_text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, f"json_decode_error: {exc.msg}"

    try:
        validated = PAYLOAD_ADAPTER.validate_python(data)
        return validated, None
    except ValidationError as exc:
        first_err = exc.errors()[0]
        loc = ".".join(str(x) for x in first_err.get("loc", []))
        return None, f"schema_error ({loc}): {first_err.get('msg', 'invalid')}"
