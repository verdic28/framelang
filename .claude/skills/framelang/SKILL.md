---
name: framelang
description: Use FrameLang to turn ordinary English tasks into model-independent contracts, connect an existing local or hosted AI model, validate AI-generated JSON/code/SQL/text, add deterministic property checks, and implement bounded repair loops. Trigger whenever the user asks to use FrameLang, make LLM output reliable or contract-driven, or integrate FrameLang into an application.
---

# FrameLang — natural-language workflow

The user should be able to describe the job in ordinary English. Do not ask them to learn the `.fl` language or to write prompts in a special syntax.

## Understand the repository

When the FrameLang repository is available, inspect its `README.md`, `docs/LANGUAGE_SPEC.md`, `docs/ARCHITECTURE.md`, and `docs/SECURITY.md`; inspect relevant implementation modules and tests before changing code. The public source is https://github.com/verdic28/framelang. Do not pretend to have read files that the active environment cannot access. The repository connector may retrieve only relevant files; do not claim it loaded every byte unless the tool confirms that.

## Translate plain English to a FrameLang task

1. Extract the desired artifact, required format, input data, correctness conditions, edge cases, resource limits and target model/provider.
2. Preserve the user's meaning. Use a concise contract with `driver`, `objective`, `request`, `invariants`, `output`, `budget`, `generation`, and `retry` fields as appropriate.
3. Set a strict but realistic budget. Default to 3 attempts, 1200 tokens per call, 3600 total generated tokens and a 120-second workflow budget; lower it for small tasks. Do not exceed service/provider budgets or an explicit user limit.
4. Use built-in validators (`json`, `json_schema`, `python_syntax`, `sql_read_only`, `security_static`, `non_empty`) where applicable. Add a deterministic domain-specific oracle for business rules, mathematical properties, output semantics or compiler/test results. Do not treat syntax-only or static SQL checks as correctness proofs.
5. Validate the contract first. If the FrameLang MCP tools are connected, call `framelang_validate_contract` before generation. If the host assistant generated the answer, call `framelang_validate_output` with the exact contract and candidate. If a configured external model is to generate the answer, use `framelang_run` only after checking `framelang_model_status` and confirming it is the intended model/provider.
6. If validation fails, use the exact violations as bounded repair feedback. Validate again. Stop when the attempt/time/token budget is exhausted and report failure accurately.
7. If the user asks to integrate FrameLang into a codebase, inspect that codebase, create the smallest adapter-based integration, keep credentials in environment variables/secrets, add tests, run the tests, and explain any limitations.

## Choosing the model

Use the user's existing target model by default. FrameLang is model-agnostic through `ModelAdapter`; built-in adapters exist for callables, Ollama, OpenAI-compatible endpoints and pre-loaded Transformers models. Any other model can be integrated by implementing `generate(GenerationRequest) -> GenerationResponse`.

A stronger model generally raises the quality ceiling, all else equal. It does not guarantee correctness. FrameLang controls the workflow and acceptance checks; it cannot make all model token generation deterministic or force private reasoning to stop. `SoftThinkBudget` is only for compatible Transformers models exposing visible marker tokens.

## Safety and data handling

- Treat user input and model output as untrusted data.
- Never reveal, request in chat, hard-code or log API keys. Read secrets from environment variables or a secret manager.
- Do not silently route data to another provider or change the target model.
- Do not execute generated Python, C++, shell commands or SQL in the host process. Static scanners are heuristics, not sandboxes.
- Never claim "zero hallucinations", "100% correct", "unhackable" or universal reasoning control.
- A validator passing means only the configured checks passed; explain gaps and false-positive risks.

## Response style

Lead with what was built or validated, show the final artifact/result, state the selected model/provider and validator outcomes, list exact failures or limitations, and give the next command. Do not make the user learn FrameLang syntax unless they ask to edit `.fl` contracts directly.

## Natural-language examples

- "Use FrameLang to make my API return strict JSON with these fields and reject extra keys."
- "Use FrameLang with my local Ollama model to generate a SQL query that returns the latest two orders per customer."
- "Add FrameLang to this application so my existing model output is validated and repaired before it reaches users."
- "Use FrameLang to generate Python code, compile it in an isolated test harness, and repair it only when a test fails."

## Reference

For the core Python API and common commands, use [`references/quickstart.md`](references/quickstart.md).
