# Agent framework integrations

FrameLang can run inside existing agent frameworks as a deterministic contract validator. These adapters are optional: they translate framework callbacks and state objects into FrameLang validation calls, but they do not replace the framework's orchestration, identity, permissions, sandbox, or retry policy.

Install only the integration extras you need:

```bash
python -m pip install "framelang-ai[openai-agents]"
python -m pip install "framelang-ai[agno]"
python -m pip install "framelang-ai[langgraph]"
python -m pip install "framelang-ai[semantic-kernel]"
python -m pip install "framelang-ai[inspect-ai]"
python -m pip install "framelang-ai[pydantic-ai]"
```

Each integration takes a FrameLang `TaskSpec` and optionally a `ValidatorRegistry`. The task's output format, JSON schema, named invariants and custom `FunctionValidator` oracles define what is checked. For argument validation, define the task schema to describe the argument object.

## OpenAI Agents SDK

Use a tool-input guardrail to reject invalid arguments before the tool body runs, and an output guardrail for the final response:

```python
from agents import Agent
from framelang import parse_task
from framelang.integrations import (
    openai_agents_output_guardrail,
    openai_agents_tool_input_guardrail,
)

task = parse_task(open("contracts/invoice.fl", encoding="utf-8").read())

agent = Agent(
    name="Invoice agent",
    instructions="Extract invoice information.",
    output_guardrails=[openai_agents_output_guardrail(task)],
    tool_input_guardrails=[openai_agents_tool_input_guardrail(task)],
)
```

The output guardrail triggers the Agents SDK's output tripwire when the contract fails. This is a terminal output gate; it does not itself ask the model to repair. The tool-input guardrail returns a reject-content result with bounded validation feedback. A tool-output guardrail is also available, but it runs after the tool has executed and cannot undo its side effects.

## Agno

Agno's `BaseGuardrail` is a blocking pre-hook. Use it for contracts over agent input:

```python
from agno.agent import Agent
from framelang import parse_task
from framelang.integrations import (
    agno_input_guardrail,
    agno_output_guardrail,
    agno_validate_output,
)

input_task = parse_task(open("contracts/request.fl", encoding="utf-8").read())
output_task = parse_task(open("contracts/response.fl", encoding="utf-8").read())

agent = Agent(
    name="Invoice agent",
    pre_hooks=[agno_input_guardrail(input_task)],
    post_hooks=[agno_output_guardrail(output_task)],
)

result = agent.run("...")
# The post-hook raises Agno OutputCheckError if the output contract fails.
# Use this explicit report as well when the caller needs structured details.
report = agno_validate_output(result, output_task)
if not report.ok:
    raise RuntimeError("FrameLang output contract failed")
```

The output guardrail is an Agno `BaseGuardrail` adapted to the `post_hooks` boundary. It raises Agno's `OutputCheckError`, which the current Agno hook runner propagates rather than swallowing. Because it is recognized as a guardrail, it remains synchronous even when AgentOS runs ordinary hooks in the background. The separate `agno_validate_output` helper returns the complete `ValidationReport` when your application needs structured details. As with any post-generation check, it cannot undo external side effects that already occurred.

## LangGraph

A contract node writes a JSON-serializable validation report into graph state. A router selects accept, repair, or terminal rejection:

```python
from langgraph.graph import END, StateGraph
from framelang import parse_task
from framelang.integrations import langgraph_contract_node, langgraph_validation_router

task = parse_task(open("contracts/invoice.fl", encoding="utf-8").read())

builder = StateGraph(dict)
builder.add_node("validate", langgraph_contract_node(
    task,
    output_key="candidate",
    report_key="framelang_validation",
))
builder.add_conditional_edges(
    "validate",
    lambda state: langgraph_validation_router(
        state,
        report_key="framelang_validation",
        attempts_key="framelang_attempts",
        max_attempts=3,
    ),
    {
        "accepted": END,
        "repair": "repair",
        "rejected": "reject",
    },
)
```

The graph must create and increment `framelang_attempts` before each validation attempt, and persist it through its checkpointer. The router never resets the counter. Wire the `repair` and `reject` nodes in your graph. A validation node is not an authorization boundary for tool calls unless it is placed before the relevant side effect.

## Microsoft Semantic Kernel (Python)

Register a function-invocation filter to validate function arguments before the function executes:

```python
from semantic_kernel import Kernel
from framelang import parse_task
from framelang.integrations import add_semantic_kernel_function_invocation_filter

kernel = Kernel()
argument_task = parse_task(open("contracts/tool-arguments.fl", encoding="utf-8").read())

add_semantic_kernel_function_invocation_filter(
    kernel,
    argument_task,
    function_names={"approve_invoice", "create_payment"},
)
```

The FrameLang task's JSON schema should describe the arguments passed to the selected functions. A failed contract raises `FrameLangContractViolation` before the filter calls `next(context)`. Catch that exception at your application boundary and map it to your user-facing or agent-facing denial policy. The filter covers Python function invocation; it does not authenticate the caller or independently enforce resource-level authorization.

## Inspect AI

Use FrameLang as a deterministic scorer in an Inspect evaluation:

```python
from inspect_ai import Task
from inspect_ai.solver import generate
from framelang import parse_task
from framelang.integrations import inspect_ai_contract_scorer

contract = parse_task(open("contracts/structured-answer.fl", encoding="utf-8").read())

task = Task(
    dataset=my_dataset,
    solver=generate(),
    scorer=inspect_ai_contract_scorer(contract),
)
```

This scorer measures whether the completion satisfies the declared contract. It does not establish factual correctness unless the contract includes an appropriate domain-specific property oracle.

## PydanticAI

Register a FrameLang validator as an output validator. A failed contract raises PydanticAI's `ModelRetry`, so PydanticAI's configured retry budget governs correction:

```python
from pydantic_ai import Agent
from framelang import parse_task
from framelang.integrations import pydantic_ai_output_validator

contract = parse_task(open("contracts/invoice.fl", encoding="utf-8").read())

agent = Agent("google-gla:gemini-2.5-flash")
agent.output_validator(pydantic_ai_output_validator(contract))
```

PydanticAI and FrameLang each have their own configuration. Set PydanticAI's output retry limits deliberately; FrameLang does not take control of the PydanticAI run loop.

## Privacy, errors and security

- Framework metadata contains the framework name, task name, contract version, pass/fail result and issue codes. It does not include the candidate output.
- Retry feedback includes validator messages. Treat custom validator messages as application-controlled data and do not include secrets in them.
- A post-tool output check happens after execution. It cannot roll back a payment, email, database write or other external side effect.
- A passing FrameLang contract proves only that the configured deterministic checks passed. It does not prove factual truth, user intent, permission, legal compliance or absence of malicious behaviour.
- The JSON Schema support is the documented FrameLang subset, not a claim of full JSON Schema compatibility.
- Python syntax and SQL checks are static checks, not execution sandboxes.

## Testing

Run the base tests:

```bash
python -m pip install -e ".[dev]"
pytest -q
```

Install the relevant extras and run optional framework integration tests:

```bash
python -m pip install -e ".[openai-agents,agno,langgraph,semantic-kernel,inspect-ai,pydantic-ai]"
pytest -q tests/test_optional_framework_integrations.py
```

Optional tests skip when their corresponding SDK is not installed. CI coverage without optional extras verifies the shared validation logic and LangGraph-compatible node/router functions; run the optional command locally or in an SDK matrix before relying on a framework-specific integration in production.
