"""Shared helpers for optional agent-framework integrations."""
from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from typing import Any

from ..models import TaskSpec
from ..validators import ValidationReport, ValidatorRegistry


class FrameLangContractViolation(ValueError):
    """Raised when a candidate does not satisfy its FrameLang contract."""

    def __init__(self, report: ValidationReport, message: str | None = None):
        self.report = report
        super().__init__(message or format_validation_issues(report))


def candidate_to_text(candidate: Any) -> str:
    """Convert common framework output values to deterministic JSON/text."""
    if isinstance(candidate, str):
        return candidate
    if hasattr(candidate, "model_dump") and callable(candidate.model_dump):
        candidate = candidate.model_dump(mode="json")
    elif is_dataclass(candidate) and not isinstance(candidate, type):
        candidate = asdict(candidate)
    try:
        return json.dumps(candidate, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"FrameLang integration cannot serialize {type(candidate).__name__} as JSON"
        ) from exc


def validate_candidate(
    candidate: Any,
    task: TaskSpec,
    validators: ValidatorRegistry | None = None,
) -> ValidationReport:
    """Validate a framework value with FrameLang's standard registry."""
    if not isinstance(task, TaskSpec):
        raise TypeError("task must be a FrameLang TaskSpec")
    rendered = candidate_to_text(candidate)
    registry = validators if validators is not None else ValidatorRegistry()
    if not isinstance(registry, ValidatorRegistry):
        raise TypeError("validators must be a FrameLang ValidatorRegistry")
    return registry.validate(rendered, task)


def report_metadata(report: ValidationReport, task: TaskSpec, framework: str) -> dict[str, Any]:
    """Return a small, privacy-conscious result suitable for framework metadata."""
    return {
        "framelang": {
            "framework": framework,
            "task_name": task.name,
            "contract_version": task.version,
            "passed": report.ok,
            "issue_codes": list(dict.fromkeys(issue.code for issue in report.issues))[:32],
        }
    }


def format_validation_issues(report: ValidationReport, max_chars: int = 2000) -> str:
    """Format bounded validation feedback without including the candidate itself."""
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    if report.ok:
        return "FrameLang contract validation passed."
    lines = [f"- [{issue.code}] {issue.message}" for issue in report.issues[:32]]
    return ("FrameLang contract validation failed:\n" + "\n".join(lines))[:max_chars]
