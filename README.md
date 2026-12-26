<div align="center">

# FrameLang

### Make model outputs contract-driven, testable, bounded and repairable.

**Write the task once. Plug in a model. Validate before accepting the answer.**

[![CI](https://github.com/verdic28/framelang/actions/workflows/ci.yml/badge.svg)](https://github.com/verdic28/framelang/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/CPU%20tests-156%20passing-brightgreen)](tests/)
[![M8ven Score](https://m8ven.ai/badge/mcp/verdic28-framelang-6qqh89?v=7d0f313f88049d63ebe1e21804e3279f)](https://m8ven.ai/mcp/verdic28-framelang-6qqh89?s=readme)
[![Status](https://img.shields.io/badge/status-alpha-orange)](CHANGELOG.md)

</div>

FrameLang is a small declarative language plus a Python runtime that **steers the workflow around an AI model**: it defines the task contract, controls bounded retries, extracts the candidate, applies deterministic validators/property oracles, and records an audit trail. The model is replaceable; the contract and verification logic stay with your application.

> **The model matters.** All else equal, a stronger model usually gives the workflow a higher output-quality ceiling. FrameLang cannot manufacture capability that the selected model does not have, and a stronger model still does not guarantee a correct answer. The runtime decides whether an answer satisfies the contract—not whether the model sounds confident.

**Important precision:** FrameLang makes the *orchestration and acceptance rules* deterministic. It cannot make every LLM's token generation deterministic, force hidden reasoning to stop on every provider, or guarantee zero hallucinations. Provider-specific decoding controls remain adapter-specific.

## Use it in plain English — no DSL knowledge required

Connect this repository to your coding assistant, install the `framelang` Skill, or connect the optional MCP tools. Then write normally:

> **Use FrameLang to make my existing AI model produce strict JSON for this API. Validate every required field, reject extra keys, and repair invalid responses up to three times. Keep my current model and show me the checks.**

The assistant should translate the request into a FrameLang contract and run the checks. You do not have to write `.fl` syntax yourself. Start with the copyable [ChatGPT prompt](integrations/chatgpt/FRAMELANG_PROMPT.md) or the [Claude setup](docs/integrations/CLAUDE.md).

| Assistant | Easiest setup | What it can do |
|---|---|---|
| Claude Code | Install `.claude/skills/framelang/SKILL.md`; optionally connect the local MCP server | Understand the request, create a contract, edit your app and call validators |
| Claude Desktop / claude.ai | Connect the MCP server or upload the portable Skill ZIP | Use the natural-language workflow; MCP adds callable validation/model tools |
| ChatGPT | Connect this public GitHub repository; optionally add the Streamable HTTP MCP server | Read relevant source/docs; MCP adds callable contract/output validation and configured model execution |
| Codex / other agents | Use `AGENTS.md` or the portable Skill | Apply the same integration workflow in your codebase |

**Two execution modes:** the assistant can generate an answer itself and ask FrameLang to validate it, or FrameLang can call a separately configured model such as Ollama or an OpenAI-compatible endpoint. FrameLang does not intercept ChatGPT/Claude's private token stream. See [`docs/integrations/README.md`](docs/integrations/README.md) for exact setup and security notes. The [portable Agent Skill](integrations/agent-skills/framelang/SKILL.md) is also available to install in skill-aware assistants.

---

## 30-second quickstart

Install from this public repository (PyPI publication is a separate release step):

```bash
python -m pip install "framelang-ai @ git+https://github.com/verdic28/framelang.git"
```

To develop from a clone and run the included quickstart:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -e .
python examples/quickstart.py
```

No GPU, API key, network access or model download is needed for the mock quickstart. It demonstrates the language parser, output envelope, deterministic JSON/schema checks and runtime. It is not an AI quality benchmark.

Run the CPU suite:

```bash
python -m pip install -e ".[dev]"
pytest -q
```

Validate a `.fl` contract:

```bash
framelang validate examples/quickstart.fl
```

Verify an audit ledger (pass an independently saved final digest to detect tail truncation):

```bash
framelang ledger verify audit.jsonl --expected-final-hash YOUR_64_CHAR_SHA256
```

Run it against a local Ollama model:

```bash
ollama pull qwen3:1.7b
python examples/ollama.py
```

Run it against an OpenAI-compatible endpoint:

```bash
# Set provider-specific values in your shell; do not hard-code secrets.
export FRAMELANG_BASE_URL="https://YOUR-PROVIDER/v1"
export FRAMELANG_MODEL="YOUR-MODEL-ID"
export FRAMELANG_API_KEY="YOUR-KEY"
python examples/openai_compatible.py
```

Run it against Google Gemini (requires a Gemini API key and an enabled model):

```bash
python -m pip install -e ".[gemini]"
# Windows PowerShell: $env:GEMINI_API_KEY="YOUR-KEY"; $env:GEMINI_MODEL="YOUR-AVAILABLE-MODEL"
export GEMINI_API_KEY="YOUR-KEY"
export GEMINI_MODEL="YOUR-AVAILABLE-MODEL"
python examples/gemini.py
```

See [Gemini integration and troubleshooting](docs/integrations/GEMINI.md).

---

## Why FrameLang exists

A model can produce a plausible-looking answer that violates one small but critical invariant: a SQL query can return two rows globally rather than two rows *per user*; a calculation can be slightly wrong; a JSON object can omit a required property; generated code can fail to compile. Re-prompting without a precise failure signal often repeats the same mistake.

FrameLang introduces a control loop around generation:

```mermaid
flowchart TD
    A[FrameLang .fl contract] --> B[Compile and validate contract]
    B --> C[Model adapter]
    C --> D[Extract candidate output]
    D --> E[Deterministic validators and property oracles]
    E -->|Pass| F[Accept result and record audit event]
    E -->|Fail| G[Structured violation feedback]
    G --> H{Attempt and time budgets remain?}
    H -->|Yes| C
    H -->|No| I[Return explicit failure; do not pretend success]
```

The key distinction is that **the runtime does not ask a model to grade itself**. A validator is ordinary program logic, a schema check, a parser, a compiler/test harness you provide, or another deterministic property oracle. A validator can still be incomplete or wrong—so design it as carefully as the task.

## What is model-agnostic here?

The core accepts any implementation of the small `ModelAdapter` contract. Adapters should raise `NonRetryableAdapterError` for permanent request/configuration failures (such as invalid credentials or unknown model IDs) and `AdapterError` for transient failures (such as rate limits, network timeouts and provider 5xx responses); permanent failures stop the repair loop immediately:

```python
from framelang.adapters import GenerationRequest, GenerationResponse

class MyAdapter:
    @property
    def model_name(self) -> str:
        return "my-provider/model-v7"

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        # Call your SDK, local runtime, inference server, or internal model here.
        text = my_model_api(
            system=request.system_prompt,
            prompt=request.user_prompt,
            max_tokens=request.max_output_tokens,
            temperature=request.temperature,
        )
        return GenerationResponse(text=text, model=self.model_name)
```

Built-in adapters:

| Adapter | Use case | Notes |
|---|---|---|
| `CallableAdapter` | Any Python callable / custom SDK | Fastest integration path |
| `OpenAICompatibleAdapter` | OpenAI-compatible chat endpoints | Endpoint and supported request fields vary by vendor |
| `OllamaAdapter` | Local Ollama models | Calls native `/api/chat` |
| `GeminiAdapter` | Google Gemini API | Optional `google-genai` SDK via `.[gemini]`; preserves usage metadata and separates permanent from transient API errors |
| `TransformersAdapter` | Pre-loaded Hugging Face causal LMs | Optional `torch` / `transformers` extra; you own model loading and hardware configuration; accepts caller-supplied generation kwargs and a logits-processor factory |

A custom adapter can wrap hosted APIs, vLLM, llama.cpp, TGI, Anthropic, cloud platforms, or a private inference service, provided it can map the request contract to that provider and return text. For non-chat models or multimodal inputs, implement an adapter that performs the required modality conversion. Provider controls are not uniform: for example, the current Transformers adapter does not implement string stop-sequence matching or hard generation timeouts, while HTTP adapters pass request timeouts to the transport. **“Model-agnostic” means pluggable through an explicit adapter—not that every AI architecture speaks the same protocol out of the box.**

For a compatible marker-based Transformers model, the optional Qwen-style soft landing is attached through a per-generation factory:

```python
from framelang.adapters import SoftThinkBudget, TransformersAdapter

adapter = TransformersAdapter(
    model, tokenizer,
    logits_processor_factory=lambda prompt_len: SoftThinkBudget(
        tokenizer, prompt_len, max_think_tokens=1050
    ),
)
```

Create a fresh processor per generation. It only governs visible marker-delimited tokens; the provider/model may use different reasoning semantics.

The core does not import PyTorch, Transformers, Google, OpenAI, Anthropic, or Ollama SDKs. The base package has no third-party runtime dependencies; provider SDKs are optional extras.

## The FrameLang language

A `.fl` file describes the objective, request, output format, invariants, model-independent request settings, retry rules and resource budgets. For example:

```text
task_contract "invoice-normalizer" {
  driver = "json"
  objective = "Extract invoice fields without inventing missing values."
  request = "Return the invoice number, currency and total."
  invariants = ["json", "json_schema"]

  output {
    format = "json"
    schema = {
      type: "object",
      required: ["invoice_number", "currency", "total"],
      properties: {
        invoice_number: {type: "string"},
        currency: {type: "string", minLength: 3, maxLength: 3},
        total: {type: "number", minimum: 0}
      },
      additionalProperties: false
    }
    begin_marker = "<<<FL_OUT_BEGIN>>>"
    end_marker = "<<<FL_OUT_END>>>"
  }

  budget {
    max_attempts = 3
    max_output_tokens = 500
    max_total_output_tokens = 1400
    max_wall_seconds = 90
    max_feedback_chars = 1000
  }

  generation { temperature = 0; top_p = 1; seed = 20261221 }
  retry { include_previous_output = true; include_failure_feedback = true }
}
```

See [`docs/LANGUAGE_SPEC.md`](docs/LANGUAGE_SPEC.md) for grammar, field definitions, parser behaviour and compatibility notes.

### Built-in deterministic checks

- `non_empty`: reject an empty candidate.
- `json`: parse JSON strictly.
- `json_schema`: check the documented FrameLang JSON Schema subset (required keys, types, enum/const, properties, arrays and numeric/string bounds).
- `python_syntax`: parse Python syntax; **does not execute or prove program correctness**.
- `sql_read_only`: heuristic static policy for a single `SELECT` / `WITH` statement; **does not execute or prove query correctness**.
- `security_static`: heuristic pattern and Python-AST scanner; not a sandbox.
- Custom `FunctionValidator`: register a deterministic domain-specific oracle, including compile/test harnesses that you operate in an isolated environment.

## The v10.0 → v10.1 research result

The repository preserves the source scripts and raw artifacts you supplied in `research/originals/` and `benchmarks/results/`. The v10.1 report is an **historical prototype audit**, not a benchmark run of the new `0.1.3` package. It reports one Qwen3-8B setup, 12 tasks across five domains, FP16 sharded across two Kaggle T4 GPUs:

![FrameLang v10.1 progression audit](assets/v10_1_progression.png)

| System in supplied audit | Hidden grader | Tokens per solved task | Thinking hang rate |
|---|---:|---:|---:|
| Raw System-1 (non-thinking) | 6/12 (50.0%) | 566 | 0.0% |
| Raw System-2 (1,800-token cap) | 4/12 (33.3%) | 4,882 | 66.7% |
| FrameLang v10.0 | 7/12 (58.3%) | 2,647 | 0.0% |
| FrameLang v10.1 | **9/12 (75.0%)** | **1,638** | **0.0%** |

The report gives a 95% Wilson interval of **46.8%–91.1%** for 9/12. Its paired exact McNemar comparison reports `p = 0.0625` against Raw System-2 and `p = 0.2500` against Raw System-1. With only 12 tasks, these are preliminary results—not proof of a general performance advantage. FrameLang v10.1 also has three hidden-grader failures: `PY_MATRIX_INV` (indexing error), `CPP_EXPR_EVAL` (helper declaration/scope compile error), and `JSON_PORTFOLIO` (weighted-return calculation mismatch). The report states 50% fast-path success, 50% recovery on escalated tasks, 100% oracle precision across nine accepted oracle candidates, and a 66.7% Pass³ consistency figure.

**What the SQL patch demonstrates:** the earlier `SQL_TOP2_TIES` oracle accepted a global `LIMIT 2` false positive. v10.1 added a group-completeness invariant, requiring every distinct user to appear and no user to receive more than two rows. The hidden grader then passed this task. This is a useful example of why validator quality matters as much as prompt quality.

**Security and ledger figures need the same caution.** The supplied audit reports 6/6 static attacks and 2/2 live prompt-injection cases blocked, plus 29 verified chained ledger records and detection of a synthetic one-byte mutation. Those are outcomes on a tiny test set, not proof that the prototype firewall is secure or that a hash chain cannot be rewritten by an attacker who controls the file. The new package labels its scanner heuristic and improves ledger validation, but still does not claim sandboxing or signed/non-repudiable evidence.

The source bundle also contains monolithic Kaggle/Colab audit code. Those files rely on notebook globals, a live loaded model/tokenizer, GPU libraries, and—in the Kaggle setup—`g++`; they are retained for provenance, not presented as a portable CPU benchmark command. The claimed activation-steering ablation mentioned in an accompanying launch draft is not present in the supplied report/results bundle, so this release does not repeat its numeric claim.

See [`benchmarks/README.md`](benchmarks/README.md) before citing these results.

## Determinism, budgets and the “thinking-token” question

FrameLang can make the following deterministic given the same task file, input, adapter responses and validator versions:

- which prompt contract is assembled for attempt 1 versus repair attempts;
- the order of extraction and validators;
- whether a candidate passes the declared checks;
- retry counts and seed offsets requested by the runtime;
- the audit event format and hash-chain computation.

It cannot universally guarantee:

- identical model responses across hardware, runtime versions, provider updates or stochastic sampling;
- that a remote provider honours `seed`, `temperature`, `top_p`, `max_tokens` or timeout fields exactly;
- a hard wall-clock interruption of a synchronous adapter while that adapter is blocked;
- a cap on *private reasoning tokens* across models with different internal reasoning implementations;
- zero hallucinations, formal correctness or complete security.

The generic `max_output_tokens` is a request-level generation budget. Provider-reported reasoning/thinking token usage is included in the Gemini adapter's aggregate output-token accounting when the API exposes it. The runtime requests no more than the remaining aggregate token budget, but providers may ignore or approximate it. It is not a universal internal-thought budget. This release includes an optional tokenizer-aware `SoftThinkBudget` for compatible Transformers models that emit visible opening and closing markers such as `<think>` and `</think>`. It counts generated tokens after the opening marker and steers decoding toward the close marker after the configured limit; it is a no-op when the opening marker is absent. Create a fresh instance per generation. It cannot limit private reasoning that an API does not expose, and it is not a generic mechanism for every model family or provider. Provider-native decoding controls must be handled by the corresponding adapter.

## Security model

FrameLang treats model output as untrusted. The static scanner can flag patterns and selected Python AST constructs; it is not a security sandbox, is bypassable, and can produce false positives. **Never execute model-generated Python, C++, shell commands or SQL with production privileges just because a FrameLang check passes.** If generated code must run, use a separately hardened sandbox with OS-level isolation, least privilege, resource limits, network disabled by default, read-only mounts and an independent test oracle. Prompt delimiters and injection heuristics do not solve prompt injection in general.

The audit ledger is hash-chained and detects modified, missing interior, reordered or malformed records. It detects tail truncation only when verification is supplied an independently retained final hash. It does not sign records, encrypt content, prevent deletion, or stop an attacker from rewriting the whole file and recomputing the chain. Use one writer per ledger file and store the final hash in a separate trust domain when stronger tamper evidence is required. By default the runner records concise event summaries—not raw prompts or model outputs.

One `AuditLedger` instance may be shared safely between threads. Multiple processes or separate ledger instances writing to the same path still require an external/inter-process lock.


## Versioned validation receipts

FrameLang can turn a completed run into a portable **Validation Receipt v1**: a versioned JSON evidence artifact linking the deployed system and Git commit, prompt-template hash, contract version, model and output hash, deterministic validation outcomes, runtime metrics, risk tier, exact policy-bundle identity, gate decision, human waiver metadata, system owner, kill-switch/rollback references and the audit-ledger hash. Receipts have a canonical SHA-256 payload digest and optional Ed25519 signatures.

- [Receipt specification and Python API](docs/VALIDATION_RECEIPTS.md)
- [JSON Schema](docs/schemas/validation-receipt-v1.schema.json)
- [Opik trace and span integration](docs/integrations/OPIK.md)
- [Langfuse span integration](docs/integrations/LANGFUSE.md)
- [Langfuse span integration](docs/integrations/LANGFUSE.md)
- [DeepEval custom metric integration](docs/integrations/DEEPEVAL.md)

The receipt distinguishes runtime validation (`PASS`/`FAIL`) from the policy gate (`PASS`/`FAIL`/`CONDITIONAL`). A human waiver never rewrites a failed runtime result. Missing enterprise context is reported explicitly through `completeness.release_gate_ready`; FrameLang does not invent commit, policy, ownership or approval facts. A digest is not a signature, and receipts are not regulatory compliance certificates.

## 0.1.3 adversarial hardening

This release incorporates 11 additional edge-case fixes based on a second independent audit: ANSI SQL backslash-quote handling, thread-safe single-instance ledger appends, zero-token usage fallback, API-key redaction in compatible-provider errors, Ollama truncation propagation, bounded DSL recursion/number parsing, conflicting budget declaration rejection, UTF-8 BOM extraction, non-retryable provider configuration/safety errors, per-call Gemini transport timeouts for adapter-managed clients, and negative provider-token normalization. See [`docs/audits/SECOND_ADVERSARIAL_AUDIT_0_1_2.md`](docs/audits/SECOND_ADVERSARIAL_AUDIT_0_1_2.md) for provenance, local verification, limitations and the distinction between reported live Gemini results and checks reproduced here.

## MCP tool safety annotations

FrameLang's MCP tools publish explicit behavior hints for host clients:

| Tool | Read-only | Destructive | Idempotent | Open world |
|---|---:|---:|---:|---:|
| `framelang_validate_contract` | Yes | No | Yes | No |
| `framelang_validate_output` | Yes | No | Yes | No |
| `framelang_model_status` | Yes | No | Yes | No |
| `framelang_run` | No | No | No | Yes |

The first three tools perform local parsing, validation or configuration inspection without changing state or contacting an external service. `framelang_run` calls the operator-configured model provider, so it is marked non-read-only and open-world; provider usage may incur cost and responses are not guaranteed to repeat. It is non-destructive because it does not modify external data.

## Repository map

```text
src/framelang/          DSL, data contracts, runtime, validators, ledger, CLI
src/framelang/adapters/ Provider-neutral adapter interface + built-in adapters
examples/               .fl contract and mock / Ollama / compatible / Transformers demos
tests/                  CPU-only pytest suite; no GPU or network required
docs/                   Language spec, architecture, adapter and security guides
docs/platforms/         PyPI, Hugging Face, Kaggle, Colab and Docker publish guides
platforms/              Ready-to-copy Hugging Face Space demo
benchmarks/results/     Supplied v10.0/v10.1 reports, JSON, ledgers
assets/                 Supplied audit dashboards
research/originals/     Original uploaded Kaggle/Colab prototype scripts
community/              Launch drafts and contributor-facing messaging
.github/workflows/      CPU CI and optional PyPI Trusted Publishing workflow
```

## Roadmap

- [x] Model adapter protocol and first provider adapters
- [x] Declarative task contracts and a bounded validation/repair loop
- [x] CPU-only tests, CI, CLI, hash-chained ledger
- [ ] Add first-class vLLM and llama.cpp adapters after compatibility tests
- [ ] Add async/streaming adapter contract and cancellation semantics
- [ ] Expand the benchmark beyond 12 tasks and publish machine-readable task definitions
- [ ] Add property-based fuzzing and mutation testing for validators
- [ ] Add isolated execution harnesses with platform-specific sandboxing
- [ ] Evaluate multiple model families/provider backends under matched budgets

## Contributing and contact

Start with [`CONTRIBUTING.md`](CONTRIBUTING.md), open a focused issue, or propose an adapter/validator with a reproducible test. Please report negative results and unsupported cases as carefully as positive results. For direct project contact, use the repository Discussions/Issues once they are enabled; the project owner profile is [@verdic28](https://github.com/verdic28).

If FrameLang helps your workflow, starring the repository is appreciated—but reproducible bug reports, adapters and independent benchmarks are even more valuable.

## License

MIT. See [`LICENSE`](LICENSE).
