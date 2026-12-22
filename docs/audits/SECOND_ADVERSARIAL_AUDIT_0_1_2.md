# Second adversarial audit: 0.1.2 findings integrated into 0.1.3

Date: 2026-12-22  
Starting release: `0.1.2`  
Starting commit reported by the auditor: `455a646cab1755a4ad72e119dfb6181468a50fb2`

## Scope and provenance

A project contributor supplied a written summary of an independent Gemini audit. The summary reports 11 newly discovered defects, a 149-case adversarial suite, mutation testing, and a live Gemini A/B/C benchmark. The detailed Canvas reports, raw JSON report and six experiment scripts were not attached as accessible files in this workspace. Consequently, their full experiments and live Gemini measurements are **reported by the independent auditor, not independently reproduced by this release's CI**.

The defect descriptions were sufficiently specific to review against the 0.1.2 source distribution and implement regression coverage. The fixes below were applied to the 0.1.3 working tree and exercised by the local CPU test suite.

## Findings integrated

| Finding | Change in 0.1.3 | Coverage |
|---|---|---|
| SQL backslash-quote bypass | SQL scrubber now follows ANSI quote termination instead of assuming backslash escapes a quote; ambiguous dialect-specific cases fail closed | `test_sql_backslash_quote_does_not_hide_statement_terminator` |
| Shared-ledger thread race | `AuditLedger` serializes load/append/verify operations for threads sharing one instance using `threading.RLock` | `test_audit_ledger_serializes_concurrent_threads_on_one_instance` |
| Zero reported tokens with non-empty output | Runner estimates usage if a provider reports zero for non-empty content | `test_reported_zero_tokens_for_nonempty_output_falls_back_to_estimate` |
| OpenAI-compatible HTTP error leaks API key | Configured key is redacted from HTTP error bodies | `test_openai_compatible_http_error_redacts_api_key` |
| Ollama truncation reason hidden | `done_reason` is propagated as `finish_reason`, including `length` | `test_ollama_length_done_reason_is_propagated` |
| DSL recursion / huge integer errors | Parser limits container nesting, caps integer literal length and converts conversion failures into located DSL errors | DSL nesting and integer regression tests |
| Non-finite float literal | Overflowing float literals are rejected as `SpecValidationError` | `test_dsl_rejects_overflowing_float_literal` |
| Conflicting budget declarations | Duplicate top-level and nested budget declarations are rejected rather than silently taking precedence | parameterized conflict regression test |
| Leading UTF-8 BOM | Output extraction strips BOMs before markers and at the beginning of extracted payloads | `test_extraction_strips_utf8_bom_before_and_after_output_marker` |
| Provider-specific retry behaviour | Reserved-option conflicts are non-retryable; Gemini safety blocks are non-retryable; adapter-managed Gemini clients use per-call timeout budgets | Gemini/OpenAI/Ollama regressions |
| Negative usage metadata | Negative or invalid token counts normalize to unavailable (`None`) across supported providers | parameterized token-parser regression test |

## Important scope limitation: audit-ledger concurrency

The lock protects a single `AuditLedger` object shared between threads. It does **not** provide an inter-process lock, nor does it coordinate two independent `AuditLedger` instances pointed at the same file. Those deployment patterns still require an external file lock or a single-writer service. The hash chain is tamper-evident, not a signature or immutable storage system.

## Local verification performed for 0.1.3

Command:

```bash
PYTHONPATH=src python -m pytest -q
```

Result in the current build environment: **133 passed, 1 skipped**. The skipped test exercises the optional Google Gen AI SDK shape and was skipped because `google-genai` was not installed in this local environment. Python compilation checks also passed.

The optional live Gemini benchmark was not run from this workspace: no Gemini API key was provided. No live API usage, latency, token counts or costs are claimed here.

## Interpretation of the live Gemini numbers reported by the auditor

The contributor's report states that, on six new tasks and 21 live Gemini API calls, raw Gemini passed 2/6, structural FrameLang passed 4/6, and FrameLang plus deterministic property oracles passed 6/6 with two live repairs. It also reports two structural false acceptances before custom arithmetic oracles were added.

These results are encouraging but small-sample and are not independently reproduced by this release. The most important engineering conclusion is supported by the defect examples: structural validity (JSON syntax/schema) does not establish arithmetic, factual or behavioral correctness. Applications must register domain-specific deterministic oracles where correctness matters.

## Remaining limitations

- Static SQL screening remains heuristic, not a dialect-complete SQL parser or a database security boundary.
- Python AST checks do not sandbox generated code.
- Prompt-injection resistance is not guaranteed by delimiters or scanners.
- Model/provider timeouts are only as strong as the adapter transport; the synchronous runtime cannot kill arbitrary Python code blocked inside a custom adapter.
- Custom property oracles can themselves be incomplete or incorrect.
- Multi-process ledger writers need external coordination.
- The live Gemini benchmark needs independent reruns on a larger task set and additional model families before broad performance claims are justified.
