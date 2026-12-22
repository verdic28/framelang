# Architecture and execution semantics

## Components

1. **DSL parser (`dsl.py`)** converts a `.fl` file into immutable `TaskSpec` configuration. It does not evaluate user code.
2. **Prompt composer (`prompts.py`)** produces the system and user messages for each attempt. Application input is serialized into an explicit untrusted-data section; delimiters are a mitigation aid, not a prompt-injection security boundary.
3. **Adapter (`adapters/`)** translates the common `GenerationRequest` into a vendor/runtime request and returns `GenerationResponse`. Adapters may differ in supported parameters and usage reporting.
4. **Runtime (`runner.py`)** calls the adapter, extracts the candidate, runs validators in a fixed order, creates structured repair feedback, enforces workflow-level budgets between synchronous calls, and emits a `RunResult`.
5. **Validators (`validators.py`)** make deterministic decisions about the candidate. Custom `FunctionValidator` wrappers let an application connect domain-specific property oracles.
6. **Audit ledger (`ledger.py`)** stores compact, canonical JSON records linked by SHA-256 hashes.

## Determinism boundary

FrameLang controls a deterministic state machine around a potentially stochastic model. With the same `TaskSpec`, input, adapter responses, validators and runtime version, prompt construction, validation order and acceptance decisions are deterministic. Generated text may vary even with a seed. Providers may update models without changing model identifiers. `temperature=0` is not a cross-provider proof of bit-identical inference.

## Execution loop

- Attempt one uses the contract without failure feedback.
- On failure, later attempts may include the previous candidate and structured validator failures.
- Seeds, when configured, are offset by 17 per attempt, matching the historical prototype's retry convention.
- A run stops on successful validation, maximum attempts, aggregate output-token budget, or the workflow wall-time deadline. Each request's token cap is clamped to the remaining aggregate budget, and the transport timeout is clamped to the remaining wall-clock budget where the adapter supports timeouts.
- The synchronous adapter call is not forcibly cancelled by `max_wall_seconds`. Configure provider/adapter timeouts and implement cancellation in a future async adapter if hard cancellation is required.
- Token use prefers provider-reported output tokens. If the adapter omits usage, FrameLang uses UTF-8 bytes divided by four as a coarse estimate and marks it as estimated. That estimate is not a model tokenizer.

## Adapter contract

```python
class ModelAdapter(Protocol):
    @property
    def model_name(self) -> str: ...
    def generate(self, request: GenerationRequest) -> GenerationResponse: ...
```

An adapter should:

- pass the two message roles faithfully;
- map `max_output_tokens`, `temperature`, `top_p`, `seed`, and `stop` when supported;
- clearly document unsupported fields and provider-specific extensions;
- for Transformers, place extra `model.generate` kwargs in `GenerationRequest.native_options` only when they do not override contract-owned fields;
- return provider usage counts if available;
- use explicit request timeouts and bound response sizes;
- never log API keys or return raw credential-bearing error details;
- avoid writing prompts or outputs to disk unless the caller explicitly asks.

The common protocol is synchronous in v0.1. The Transformers adapter currently does not enforce string stop sequences or wall-clock cancellation. `SoftThinkBudget` is an optional Transformers logits processor for tokenizers that visibly emit configured opening/closing markers; it is stateful, batch-size-one, and only caps the exposed trace after the opening marker, not private provider reasoning. Streaming, tools/function calls, images/audio/video, structured provider-native JSON mode, async calls and cancellation will be separate capabilities rather than pretend to exist on every backend. The runtime rejects combined prompt material above 8 MiB and provider text above 4 MiB.

## Extending validators

```python
from framelang import FunctionValidator, FrameLangEngine
from framelang.validators import ValidatorRegistry

registry = ValidatorRegistry()
registry.register(FunctionValidator(
    "my_invariant",
    lambda output, task: "expected marker missing" if "OK" not in output else True,
))
engine = FrameLangEngine(adapter, validators=registry)
```

Use independent, deterministic logic and test validators against both valid and adversarial invalid candidates. A validator that repeats the model's assumptions is not an independent oracle. Avoid false positives: a false pass is typically more dangerous than a false rejection.

## Failure semantics

Adapter errors, extraction errors, unknown validator names and invariant violations fail closed for the current attempt. Errors are included in `RunResult.validation` with a stable code. The runner returns the final candidate and diagnostics even when the task fails. Applications must check `result.passed` before using the output.


## Provider error classification

Adapters should distinguish permanent failures from transient failures. Raise `NonRetryableAdapterError` for a request that will not succeed unchanged (for example, an invalid model identifier, malformed request or rejected credentials). Raise `AdapterError` for failures that may succeed on a subsequent attempt (for example, rate limits, transport timeouts and provider server errors). `FrameLangEngine` stops immediately after a `NonRetryableAdapterError`; retryable errors consume the configured attempt budget. Provider-specific `Retry-After` and exponential backoff may be implemented in adapters or a future retry policy.

The optional `GeminiAdapter` uses the official `google-genai` SDK. It reports usage metadata when available, includes provider-reported thinking tokens in aggregate output-budget accounting, filters thought-marked content parts from the returned candidate text, and treats explicit `MAX_TOKENS` finishes as incomplete generations. CI tests it with fake clients; live Gemini API calls are never part of the default test suite.
