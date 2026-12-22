"""OpenAI Agents SDK guardrail factories backed by FrameLang contracts.

Install with: pip install 'framelang-ai[openai-agents]'.
The SDK is imported lazily and native guardrail objects are returned.
"""
from __future__ import annotations

from typing import Any

from ..models import TaskSpec
from ..validators import ValidatorRegistry
from ._frameworks import format_validation_issues, report_metadata, validate_candidate


def output_guardrail(
    task: TaskSpec,
    *,
    validators: ValidatorRegistry | None = None,
    name: str | None = None,
) -> Any:
    """Create a final-output guardrail. It does not roll back prior tool side effects."""
    try:
        from agents.guardrail import GuardrailFunctionOutput, OutputGuardrail
    except ImportError as exc:  # pragma: no cover - optional SDK
        raise RuntimeError("Install with pip install 'framelang-ai[openai-agents]'") from exc

    def check(_context: Any, _agent: Any, output: Any) -> Any:
        report = validate_candidate(output, task, validators)
        return GuardrailFunctionOutput(
            output_info=report_metadata(report, task, "openai-agents"),
            tripwire_triggered=not report.ok,
        )

    return OutputGuardrail(guardrail_function=check, name=name or f"framelang:{task.name}")


def tool_input_guardrail(
    task: TaskSpec,
    *,
    validators: ValidatorRegistry | None = None,
    name: str | None = None,
) -> Any:
    """Create a guardrail that rejects invalid JSON tool arguments before execution."""
    try:
        from agents.tool_guardrails import ToolGuardrailFunctionOutput, ToolInputGuardrail
    except ImportError as exc:  # pragma: no cover - optional SDK
        raise RuntimeError("Install with pip install 'framelang-ai[openai-agents]'") from exc

    def check(data: Any) -> Any:
        report = validate_candidate(data.context.tool_arguments, task, validators)
        metadata = report_metadata(report, task, "openai-agents")
        if report.ok:
            return ToolGuardrailFunctionOutput.allow(output_info=metadata)
        return ToolGuardrailFunctionOutput.reject_content(
            message=format_validation_issues(report),
            output_info=metadata,
        )

    return ToolInputGuardrail(
        guardrail_function=check,
        name=name or f"framelang:{task.name}:tool-input",
    )


def tool_output_guardrail(
    task: TaskSpec,
    *,
    validators: ValidatorRegistry | None = None,
    name: str | None = None,
) -> Any:
    """Create a post-tool guardrail; use input guardrails to block before side effects."""
    try:
        from agents.tool_guardrails import ToolGuardrailFunctionOutput, ToolOutputGuardrail
    except ImportError as exc:  # pragma: no cover - optional SDK
        raise RuntimeError("Install with pip install 'framelang-ai[openai-agents]'") from exc

    def check(data: Any) -> Any:
        report = validate_candidate(data.output, task, validators)
        metadata = report_metadata(report, task, "openai-agents")
        if report.ok:
            return ToolGuardrailFunctionOutput.allow(output_info=metadata)
        return ToolGuardrailFunctionOutput.reject_content(
            message=format_validation_issues(report),
            output_info=metadata,
        )

    return ToolOutputGuardrail(
        guardrail_function=check,
        name=name or f"framelang:{task.name}:tool-output",
    )
