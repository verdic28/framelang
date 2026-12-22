from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from framelang.models import OutputSpec, TaskSpec


def _task() -> TaskSpec:
    return TaskSpec(
        name="invoice",
        prompt="Validate an invoice object.",
        output=OutputSpec(
            format="json",
            schema={
                "type": "object",
                "required": ["invoice_id", "total"],
                "properties": {
                    "invoice_id": {"type": "string"},
                    "total": {"type": "number", "minimum": 0},
                },
                "additionalProperties": False,
            },
        ),
    )


def test_openai_agents_output_guardrail_uses_native_tripwire():
    pytest.importorskip("agents")
    from framelang.integrations.openai_agents import output_guardrail

    guardrail = output_guardrail(_task())
    result = asyncio.run(
        guardrail.run(
            context=None,
            agent=None,
            agent_output={"invoice_id": "INV-1", "total": -1},
        )
    )
    assert result.output.tripwire_triggered is True
    assert result.output.output_info["framelang"]["passed"] is False


def test_openai_agents_tool_input_guardrail_rejects_before_tool_body():
    pytest.importorskip("agents")
    from agents.tool_guardrails import ToolInputGuardrailData
    from framelang.integrations.openai_agents import tool_input_guardrail

    guardrail = tool_input_guardrail(_task())
    context = SimpleNamespace(tool_arguments='{"invoice_id":"INV-1","total":-1}')
    data = ToolInputGuardrailData(context=context, agent=None)
    result = asyncio.run(guardrail.run(data))
    assert result.behavior["type"] == "reject_content"


def test_agno_input_guardrail_is_a_native_base_guardrail():
    pytest.importorskip("agno")
    from agno.exceptions import InputCheckError
    from agno.guardrails.base import BaseGuardrail
    from framelang.integrations.agno import input_guardrail

    guardrail = input_guardrail(_task())
    assert isinstance(guardrail, BaseGuardrail)
    bad_input = SimpleNamespace(
        input_content_string=lambda: '{"invoice_id":"INV-1","total":-1}'
    )
    with pytest.raises(InputCheckError):
        guardrail.check(bad_input)


def test_agno_explicit_output_validation_returns_report():
    pytest.importorskip("agno")
    from framelang.integrations.agno import validate_output

    output = SimpleNamespace(content={"invoice_id": "INV-1", "total": -1})
    report = validate_output(output, _task())
    assert report.ok is False


def test_agno_output_guardrail_raises_output_check_error():
    pytest.importorskip("agno")
    from agno.exceptions import OutputCheckError
    from agno.guardrails.base import BaseGuardrail
    from framelang.integrations.agno import output_guardrail

    guardrail = output_guardrail(_task())
    assert isinstance(guardrail, BaseGuardrail)
    bad_output = SimpleNamespace(content={"invoice_id": "INV-1", "total": -1})
    with pytest.raises(OutputCheckError):
        guardrail.check(bad_output)


def test_agno_output_guardrail_async_check_raises_output_check_error():
    pytest.importorskip("agno")
    from agno.exceptions import OutputCheckError
    from framelang.integrations.agno import output_guardrail

    guardrail = output_guardrail(_task())
    bad_output = SimpleNamespace(content={"invoice_id": "INV-1", "total": -1})
    with pytest.raises(OutputCheckError):
        asyncio.run(guardrail.async_check(bad_output))


def test_semantic_kernel_filter_blocks_before_next():
    pytest.importorskip("semantic_kernel")
    from semantic_kernel.filters import FunctionInvocationContext
    from framelang.integrations import FrameLangContractViolation
    from framelang.integrations.semantic_kernel import function_invocation_filter

    callback = function_invocation_filter(_task())
    context = MagicMock(spec=FunctionInvocationContext)
    context.function = SimpleNamespace(name="create_payment")
    context.arguments = {"invoice_id": "INV-1", "total": -1}
    called = []

    async def next_filter(_context):
        called.append(True)

    with pytest.raises(FrameLangContractViolation):
        asyncio.run(callback(context, next_filter))
    assert called == []


def test_inspect_ai_scorer_returns_incorrect_for_invalid_contract():
    pytest.importorskip("inspect_ai")
    from framelang.integrations.inspect_ai import contract_scorer

    scorer = contract_scorer(_task())
    state = SimpleNamespace(
        output=SimpleNamespace(completion='{"invoice_id":"INV-1","total":-1}')
    )
    score = asyncio.run(scorer(state, target=None))
    assert score.value == "I"


def test_pydantic_ai_output_validator_raises_model_retry():
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import ModelRetry
    from framelang.integrations.pydantic_ai import output_validator

    validator = output_validator(_task())
    with pytest.raises(ModelRetry):
        asyncio.run(validator(None, {"invoice_id": "INV-1", "total": -1}))
