"""LangGraph state-node helpers for FrameLang contract validation."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable

from ..models import TaskSpec
from ..validators import ValidationIssue, ValidationReport, ValidatorRegistry
from ._frameworks import validate_candidate


def contract_node(
    task: TaskSpec,
    *,
    output_key: str = "output",
    report_key: str = "framelang_validation",
    validators: ValidatorRegistry | None = None,
) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    """Create a LangGraph-compatible node returning a checkpointable state update."""
    if not output_key or not report_key:
        raise ValueError("output_key and report_key must be non-empty")
    if output_key == report_key:
        raise ValueError("output_key and report_key must be different")

    def node(state: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(state, Mapping):
            raise TypeError("LangGraph state must be a mapping")
        if output_key not in state:
            report = ValidationReport(
                False,
                (ValidationIssue("missing_output", f"state has no {output_key!r} key"),),
            )
        else:
            report = validate_candidate(state[output_key], task, validators)
        serialized = {
            "ok": report.ok,
            "task_name": task.name,
            "contract_version": task.version,
            "issues": [
                {"code": i.code[:128], "message": i.message[:500]}
                for i in report.issues[:32]
            ],
        }
        return {
            report_key: serialized,
            "framelang_passed": report.ok,
            "framelang_issue_codes": list(dict.fromkeys(i.code for i in report.issues)),
        }

    return node


def validation_router(
    state: Mapping[str, Any],
    *,
    report_key: str = "framelang_validation",
    attempts_key: str = "framelang_attempts",
    max_attempts: int = 3,
    accepted: str = "accepted",
    repair: str = "repair",
    rejected: str = "rejected",
) -> str:
    """Route to accept, repair, or terminal reject using a persisted attempt count.

    The graph must increment and checkpoint attempts_key itself. This helper
    never resets attempt counters when a graph is resumed.
    """
    if not isinstance(state, Mapping):
        raise TypeError("LangGraph state must be a mapping")
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    report = state.get(report_key)
    if not isinstance(report, Mapping) or not isinstance(report.get("ok"), bool):
        raise ValueError(f"state[{report_key!r}] must contain a serialized FrameLang report")
    if report["ok"]:
        return accepted
    attempts = state.get(attempts_key, 1)
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        raise ValueError(f"state[{attempts_key!r}] must be a positive integer")
    return repair if attempts < max_attempts else rejected
