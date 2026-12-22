"""Agno guardrail and explicit output-validation helpers.

Agno BaseGuardrail is a blocking input pre-hook. Output validation is exposed
as an explicit post-run operation rather than advertised as a blocking
post-hook, because generic post-hook exception handling is not a guaranteed
fail-closed output gate in all run modes.
"""
from __future__ import annotations

from typing import Any

from ..models import TaskSpec
from ..validators import ValidationReport, ValidatorRegistry
from ._frameworks import format_validation_issues, report_metadata, validate_candidate


def input_guardrail(
    task: TaskSpec,
    *,
    validators: ValidatorRegistry | None = None,
    name: str | None = None,
) -> Any:
    """Return an Agno BaseGuardrail that rejects invalid input before generation."""
    try:
        from agno.exceptions import InputCheckError
        from agno.guardrails.base import BaseGuardrail
    except ImportError as exc:  # pragma: no cover - optional SDK
        raise RuntimeError("Install with pip install 'framelang-ai[agno]'") from exc

    class FrameLangInputGuardrail(BaseGuardrail):
        def __init__(self) -> None:
            self.name = name or f"framelang:{task.name}"

        def check(self, run_input: Any) -> None:
            if run_input is None:
                raise InputCheckError("FrameLang received no Agno run input.")
            if hasattr(run_input, "input_content_string"):
                candidate = run_input.input_content_string()
            else:
                candidate = getattr(run_input, "input_content", run_input)
            report = validate_candidate(candidate, task, validators)
            if not report.ok:
                raise InputCheckError(format_validation_issues(report))

        async def async_check(self, run_input: Any) -> None:
            self.check(run_input)

    return FrameLangInputGuardrail()


def validate_output(
    run_output: Any,
    task: TaskSpec,
    *,
    validators: ValidatorRegistry | None = None,
) -> ValidationReport:
    """Explicitly validate Agno RunOutput.content after Agent.run() or arun()."""
    if run_output is None or not hasattr(run_output, "content"):
        raise TypeError("run_output must expose Agno RunOutput.content")
    return validate_candidate(run_output.content, task, validators)


def output_metadata(report: ValidationReport, task: TaskSpec) -> dict[str, Any]:
    """Build privacy-conscious metadata for an application-owned run record."""
    return report_metadata(report, task, "agno")
