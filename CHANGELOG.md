## Changelog

All notable changes to FrameLang are documented here.

## 0.1.5 — 2026-12-22

Observability integrations for portable validation receipts.

- Added reusable, lazily loaded integrations to attach verified receipt references to active Opik traces and spans and Langfuse v5 spans.
- Added a compact, allow-listed metadata projection containing receipt ID/digest, schema version, system/task identifiers, runtime verdict, gate decision, risk tier and evidence-completeness flag.
- Added privacy-focused behavior: integration helpers reject internally invalid receipts and do not copy raw prompts, raw outputs, secrets or human waiver reasons into trace metadata.
- Updated Opik example to use both trace and span metadata; added a Langfuse v5 example and documentation.
- Expanded CPU tests for trace/span attachment, metadata minimization, receipt tampering and integration injection.
- Updated package and MCP server versions to 0.1.5.

## 0.1.4 — 2026-12-22

Versioned validation receipts and interoperability.

- Added a portable Validation Receipt v1 with system/deployment identity, Git commit, prompt-template and output hashes, contract version, observed model IDs, per-attempt results, failure codes, latency/token metrics, risk tier, exact policy-bundle identity and gate decision.
- Added explicit human override records with approver, reason, approval/expiry timestamps, waiver ID and optional ticket reference. Expired or not-yet-active overrides are rejected; overrides do not rewrite the runtime validation verdict.
- Added named system owner, kill-switch and rollback-test references plus a `release_gate_ready` completeness check that reports missing evidence rather than inventing it.
- Added canonical SHA-256 payload integrity and optional Ed25519 signing/verification via the `signing` extra.
- Added `framelang receipt verify` CLI command, JSON Schema, tests, and Opik/DeepEval integration examples.
- Added explicit security boundaries: caller-supplied governance metadata is shape-validated, not independently attested; a digest alone is not a signature or external anchor.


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


## 0.1.3 — 2026-12-22

Deep adversarial hardening based on a second independent audit.

- Rejected SQL backslash-quote sequences that could hide a statement terminator under ANSI SQL quoting rules.
- Made one `AuditLedger` instance safe for concurrent thread appends using an `RLock`; multiple processes or multiple instances writing one file still require an external lock.
- Treated provider-reported zero output tokens for non-empty output as missing usage and applied the runtime estimate.
- Redacted configured OpenAI-compatible API keys from HTTP error bodies.
- Propagated Ollama `done_reason`, including `length`, so truncation cannot appear as a normal stop.
- Added a DSL nesting-depth bound, huge-integer guard, non-finite float rejection and conflicting budget-field detection.
- Stripped leading UTF-8 BOMs from raw outputs and extracted marker payloads.
- Classified reserved native-option conflicts as non-retryable for Gemini, Ollama and OpenAI-compatible adapters.
- Classified Gemini safety blocks as non-retryable and applied per-call transport timeouts for adapter-managed clients.
- Normalized negative provider token counts to unavailable usage across provider adapters.
- Added a dedicated regression suite for these cases.

Local validation in the build environment: 133 tests passed; one optional Google SDK shape test was skipped because `google-genai` was not installed in this environment. The GitHub Gemini CI job installs the optional SDK and exercises its adapter-specific checks. Live Gemini benchmark claims from the independent report are not treated as reproduced by this package test run.
