"""PydanticAI output-validator adapter for FrameLang contracts."""
from __future__ import annotations

from typing import Any, Callable

from ..models import TaskSpec
from ..validators import ValidatorRegistry
from ._frameworks import format_validation_issues, validate_candidate


def output_validator(
    task: TaskSpec,
    *,
    validators: ValidatorRegistry | None = None,
    name: str | None = None,
) -> Callable[..., Any]:
    """Return a PydanticAI-compatible output-validator function.

    Register the returned callable with agent.output_validator(...). Failed
    reports raise ModelRetry, bounded by PydanticAI's configured retry budget.
    """
    try:
        from pydantic_ai import ModelRetry
    except ImportError as exc:  # pragma: no cover - optional SDK
        raise RuntimeError(
            "Install with pip install 'framelang-ai[pydantic-ai]'"
        ) from exc

    async def validate(_ctx: Any, output: Any) -> Any:
        report = validate_candidate(output, task, validators)
        if not report.ok:
            raise ModelRetry(format_validation_issues(report))
        return output

    validate.__name__ = name or f"framelang_{task.name.replace('-', '_')}_output_validator"
    return validate
