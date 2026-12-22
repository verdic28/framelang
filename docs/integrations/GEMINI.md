# Google Gemini integration

FrameLang includes an optional native `GeminiAdapter` built on Google's official `google-genai` Python SDK. It does not require the SDK for the base FrameLang installation.

## Install

```bash
python -m pip install "framelang-ai[gemini]"
```

For development from a clone:

```bash
python -m pip install -e ".[gemini,dev]"
```

## Configure credentials and model

Set credentials in the environment. Do not put API keys in source code, `.fl` files, commits, logs or issue reports.

Windows PowerShell:

```powershell
$env:GEMINI_API_KEY = "YOUR_API_KEY"
$env:GEMINI_MODEL = "YOUR_ENABLED_MODEL_ID"
python examples/gemini.py
```

Linux/macOS:

```bash
export GEMINI_API_KEY="YOUR_API_KEY"
export GEMINI_MODEL="YOUR_ENABLED_MODEL_ID"
python examples/gemini.py
```

Choose a model identifier available to your Google AI Studio / Gemini API project. Model availability, supported generation options, quota and pricing can vary by account, project and release. Do not assume an old model identifier remains enabled.

## Use from Python

```python
import os
from framelang import FrameLangEngine, parse_task
from framelang.adapters import GeminiAdapter

task = parse_task('''
task "strict-json" {
  request = "Return a JSON object with a greeting and language."
  invariants = ["json", "json_schema"]
  output {
    format = "json"
    schema = {
      type: "object",
      required: ["greeting", "language"],
      properties: {greeting: {type: "string"}, language: {type: "string"}},
      additionalProperties: false
    }
  }
  budget {
    max_attempts = 2
    max_output_tokens = 256
    max_total_output_tokens = 512
    max_wall_seconds = 45
  }
}
''')

adapter = GeminiAdapter(model=os.environ["GEMINI_MODEL"])
result = FrameLangEngine(adapter).run(task)
print(result.to_dict())
if not result.passed:
    raise SystemExit(1)
```

The SDK obtains the API key from `GEMINI_API_KEY` when `api_key` is not passed explicitly. Passing `api_key=` is supported for programmatic secret managers; the adapter redacts that value from exception text before returning diagnostics.

## Supported request mapping

The adapter maps FrameLang's system prompt, user prompt, maximum output tokens, temperature, top-p, seed and stop sequences to Google's `GenerateContentConfig`. Provider-specific options can be supplied in `GenerationSpec.native_options`, for example `thinking_config`, subject to the installed SDK/model's support. Native options cannot override FrameLang-owned request fields.

The adapter returns provider-reported prompt tokens, candidate output tokens, thought-token counts, total-token count, finish reason and response ID when the SDK provides them. For FrameLang's aggregate output budget, `GenerationResponse.output_tokens` includes candidate output tokens plus provider-reported thought tokens. The detailed split remains in response metadata. Missing usage values remain `None`; they are not fabricated.

Only non-thought candidate text parts are returned as the model output when the SDK identifies thought parts. Thought-token usage is retained as metadata; private reasoning content is not requested or stored by this adapter.

## Retry behaviour

Known permanent client/configuration status codes (400, 401, 403, 404, 405, 413, 415 and 422) are raised as `NonRetryableAdapterError`, so FrameLang does not waste the remaining retry budget on a request that will not succeed unchanged. Rate limits, server errors and unclassified transport errors remain retryable `AdapterError` failures. Applications may wrap the adapter to implement provider-specific `Retry-After` handling or exponential backoff.

## Limits and safety

- A `MAX_TOKENS` finish reason is treated as an incomplete generation by FrameLang, even if the returned fragment happens to parse.
- For clients created by `GeminiAdapter`, each request uses a Google Gen AI client configured with that request's remaining timeout budget. If you inject a pre-built `client=`, its transport timeout remains caller-managed unless you also provide `client_factory(timeout_seconds)` to create per-call clients. The synchronous FrameLang engine detects wall-time overruns after an adapter returns, but cannot forcibly kill an arbitrary blocked Python call.
- Gemini's model, API version, quota, output limits and thinking controls are provider-owned. FrameLang can only request controls the selected model/API supports.
- The adapter does not make Gemini generation deterministic. It requests the configured sampling/seed values where supported.
- Live calls require a valid `GEMINI_API_KEY`, an available model identifier and applicable quota. CI uses fake clients and makes no paid/live API calls.

## Official references

- [Gemini API documentation](https://ai.google.dev/gemini-api/docs)
- [Gemini API getting started](https://ai.google.dev/gemini-api/docs/get-started)
- [Google Gen AI Python SDK](https://github.com/googleapis/python-genai)
- [Model selection](https://ai.google.dev/gemini-api/docs/models)
