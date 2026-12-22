# Changelog

All notable changes to FrameLang are documented here.

## 0.1.0 — 2026-12-21

Initial public package foundation.

- Introduced the `task` / `task_contract` DSL and strict parser.
- Added a provider-neutral generation request/response contract.
- Added callable, OpenAI-compatible, Ollama and optional Transformers adapters.
- Added bounded fast-path / repair orchestration with deterministic validation gates.
- Added JSON and a documented JSON Schema subset, Python syntax and read-only SQL checks, and custom property-oracle registration.
- Added output extraction, budget accounting and hash-chained audit events.
- Preserved the supplied v10.0/v10.1 prototype sources and benchmark evidence with caveats.


## 0.1.1 — 2026-12-21

Natural-language agent integrations and MCP tools.

- Added a portable `framelang` Agent Skill and Claude Code project skill.
- Added shared `AGENTS.md`, `CLAUDE.md` and GitHub Copilot repository instructions.
- Added optional MCP tools for contract validation, candidate-output validation, model configuration status and bounded execution against a server-configured model.
- Added optional Python 3.11+ MCP SDK extra and local stdio / Streamable HTTP launch modes.
- Added ChatGPT, Claude, Codex and MCP setup guides plus natural-language starter prompts.
- Added CPU tests for MCP tool logic and server registration.
- Added a GitHub social-preview graphic and updated first-run documentation.

## 0.1.2 — 2026-12-22

Hardening informed by independent adversarial and Gemini integration testing.

- Fixed malformed adapter return handling and permanent-versus-transient provider error retries.
- Corrected final-attempt wall-time and aggregate-token budget stop reasons.
- Made JSON Schema enum/const equality JSON-type-aware and added an explicit JSON nesting limit.
- Enforced strict legacy output-envelope marker pairing and moved previous model output into JSON-framed untrusted user data.
- Expanded SQL read-only heuristics for mutating statements, executable comments, unsafe functions, `SELECT INTO`, lexical errors and repeated semicolons.
- Expanded Python static import/dynamic-execution checks.
- Added an optional native Gemini adapter using the official `google-genai` SDK and CPU-only fake-client tests.
- Added regression tests for the reproduced adversarial cases.

Static checks remain heuristics, not a sandbox. Live Gemini API tests require a user-provided `GEMINI_API_KEY` and are not run in CI.
