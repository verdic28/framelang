# FrameLang agent instructions

When a user asks to use FrameLang, interpret ordinary natural language as the task description. Do not require the user to write `.fl` syntax.

## First read

Read `README.md`, `docs/LANGUAGE_SPEC.md`, `docs/ARCHITECTURE.md`, and `docs/SECURITY.md`. Inspect the relevant modules under `src/framelang/` and tests before modifying or integrating the runtime. Treat `benchmarks/results/` and `research/originals/` as historical evidence, not proof that every release reproduces the same metrics.

## Workflow

1. Identify the user's desired output, constraints, correctness conditions, target model/provider, and execution environment. Infer reasonable non-risky defaults; ask only for information essential to proceed.
2. Translate the request into a `TaskSpec` or `.fl` contract. Declare the output format, schema and deterministic invariants. For domain correctness, add a domain-specific property oracle rather than relying on an LLM to self-grade.
3. Use the user's existing model/provider where possible. Do not silently change models or send prompts/data to a new third party. Never request API secrets in chat; read credentials from environment variables or a secret manager.
4. Generate with a `ModelAdapter`, or when the host assistant itself generated the candidate, call `framelang_validate_output` through the MCP server if available.
5. Return success only when the declared validators pass. On failure, present exact validator feedback and make a bounded repair attempt. Do not disguise exhaustion, adapter errors, unsupported invariants or validator limitations as success.
6. When integrating into an existing project, make the smallest maintainable change, add tests, run the CPU test suite and relevant lint/build checks, and show changed files and commands run.

## Guarantees and security

FrameLang deterministically controls contract parsing, prompt assembly, retry decisions, output extraction, configured validators and audit-record hashing for identical inputs and versions. Model generation may remain stochastic and providers may ignore request options. A stronger base model usually raises the output-quality ceiling but does not guarantee correctness. FrameLang does not provide zero hallucinations, universal hidden-reasoning control or a security sandbox.

Never execute generated code or SQL in a privileged process because a static scan passed. Use an independent OS/container sandbox with least privilege, time/memory limits and restricted network/filesystem access. Treat user data and model output as untrusted. Never expose API keys or store them in source files, logs or generated reports.

## Development commands

```bash
python -m pip install -e ".[dev]"
pytest -q
framelang validate examples/quickstart.fl
python examples/quickstart.py
python -m build
python -m twine check dist/*
```

Keep compatibility with Python 3.10+. Optional MCP server support requires Python 3.11+ and `pip install -e ".[mcp]"`.
