"""Inspect AI deterministic scorer backed by a FrameLang TaskSpec."""
from __future__ import annotations

from typing import Any

from ..models import TaskSpec
from ..validators import ValidatorRegistry
from ._frameworks import format_validation_issues, report_metadata, validate_candidate


def contract_scorer(
    task: TaskSpec,
    *,
    validators: ValidatorRegistry | None = None,
    name: str = "framelang_contract",
) -> Any:
    """Create an Inspect AI scorer that measures deterministic contract compliance.

    It does not grade factual correctness unless the TaskSpec has an appropriate
    domain-specific FunctionValidator oracle.
    """
    try:
        from inspect_ai.scorer import CORRECT, INCORRECT, Score, accuracy, scorer
    except ImportError as exc:  # pragma: no cover - optional SDK
        raise RuntimeError("Install with pip install 'framelang-ai[inspect-ai]'") from exc

    @scorer(metrics=[accuracy()], name=name)
    def framelang_scorer():
        async def score(state: Any, target: Any) -> Any:
            report = validate_candidate(state.output.completion, task, validators)
            explanation = (
                "FrameLang contract passed."
                if report.ok
                else format_validation_issues(report)
            )
            return Score(
                value=CORRECT if report.ok else INCORRECT,
                explanation=explanation,
                metadata=report_metadata(report, task, "inspect-ai"),
            )
        return score

    return framelang_scorer()
