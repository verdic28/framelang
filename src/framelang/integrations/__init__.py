"""Optional integrations for attaching FrameLang evidence to observability tools.

Importing this package has no third-party SDK side effects. Integration SDKs are
imported lazily only when the corresponding attach helper is called without an
injected client/context object.
"""

from .receipts import (
    attach_receipt_to_langfuse_current_span,
    attach_receipt_to_opik_context,
    receipt_trace_metadata,
)

from ._frameworks import FrameLangContractViolation
from .agno import input_guardrail as agno_input_guardrail, output_guardrail as agno_output_guardrail, validate_output as agno_validate_output
from .inspect_ai import contract_scorer as inspect_ai_contract_scorer
from .langgraph import contract_node as langgraph_contract_node, validation_router as langgraph_validation_router
from .openai_agents import (
    output_guardrail as openai_agents_output_guardrail,
    tool_input_guardrail as openai_agents_tool_input_guardrail,
    tool_output_guardrail as openai_agents_tool_output_guardrail,
)
from .pydantic_ai import output_validator as pydantic_ai_output_validator
from .semantic_kernel import (
    add_function_invocation_filter as add_semantic_kernel_function_invocation_filter,
    function_invocation_filter as semantic_kernel_function_invocation_filter,
)

__all__ = [
    "receipt_trace_metadata",
    "attach_receipt_to_opik_context",
    "attach_receipt_to_langfuse_current_span",
    "FrameLangContractViolation",
    "openai_agents_output_guardrail",
    "openai_agents_tool_input_guardrail",
    "openai_agents_tool_output_guardrail",
    "agno_input_guardrail",
    "agno_output_guardrail",
    "agno_validate_output",
    "langgraph_contract_node",
    "langgraph_validation_router",
    "add_semantic_kernel_function_invocation_filter",
    "semantic_kernel_function_invocation_filter",
    "inspect_ai_contract_scorer",
    "pydantic_ai_output_validator",
]
