"""Microsoft Semantic Kernel Python function-invocation filter for FrameLang."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from ..models import TaskSpec
from ..validators import ValidatorRegistry
from ._frameworks import FrameLangContractViolation, validate_candidate


def function_invocation_filter(
    task: TaskSpec,
    *,
    validators: ValidatorRegistry | None = None,
    function_names: set[str] | None = None,
) -> Callable[[Any, Callable[[Any], Any]], Any]:
    """Create an async filter validating function arguments before execution.

    The TaskSpec output schema should describe the function argument object.
    """
    try:
        from semantic_kernel.filters import FunctionInvocationContext
    except ImportError as exc:  # pragma: no cover - optional SDK
        raise RuntimeError(
            "Install with pip install 'framelang-ai[semantic-kernel]'"
        ) from exc

    selected = set(function_names) if function_names is not None else None

    async def filter_function(context: Any, next: Callable[[Any], Any]) -> None:
        if not isinstance(context, FunctionInvocationContext):
            raise TypeError("context must be Semantic Kernel FunctionInvocationContext")
        function = context.function
        function_name = getattr(function, "name", None)
        if selected is not None and function_name not in selected:
            await next(context)
            return
        arguments = context.arguments
        if not isinstance(arguments, Mapping):
            raise TypeError("Semantic Kernel function arguments must be a mapping")
        report = validate_candidate(dict(arguments), task, validators)
        if not report.ok:
            details = "; ".join(f"{i.code}: {i.message}" for i in report.issues[:16])
            raise FrameLangContractViolation(
                report,
                "FrameLang blocked Semantic Kernel function invocation: " + details,
            )
        await next(context)

    return filter_function


def add_function_invocation_filter(
    kernel: Any,
    task: TaskSpec,
    *,
    validators: ValidatorRegistry | None = None,
    function_names: set[str] | None = None,
) -> Callable[[Any, Callable[[Any], Any]], Any]:
    """Register the FrameLang filter on a Semantic Kernel instance."""
    try:
        from semantic_kernel.filters import FilterTypes
    except ImportError as exc:  # pragma: no cover - optional SDK
        raise RuntimeError(
            "Install with pip install 'framelang-ai[semantic-kernel]'"
        ) from exc
    callback = function_invocation_filter(
        task, validators=validators, function_names=function_names
    )
    kernel.add_filter(FilterTypes.FUNCTION_INVOCATION, callback)
    return callback
