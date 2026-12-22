# FrameLang task-contract language — v1

Status: alpha specification implemented by `framelang==0.1.5`.

## 1. Purpose

A `.fl` file declares a task request and the runtime policy used to obtain and validate its candidate output. The file is parsed into a frozen `TaskSpec` dataclass (nested mapping values are not deeply immutable); it is not executable Python and cannot call arbitrary functions. Applications attach custom validators in Python.

The initial syntax is intentionally a *task contract DSL*. It is not yet a general-purpose programming language with loops, expressions, imports, functions or a compiler target. The runtime is the interpreter for the contract.

## 2. Canonical example

```text
task_contract "classify-ticket" {
  version = "1"
  driver = "json"
  objective = "Return a compact classification."
  request = "Classify the ticket into one of the allowed categories."
  system = "Do not invent customer details."
  invariants = ["json", "json_schema"]

  output {
    format = "json"
    schema = {
      type: "object",
      required: ["category", "priority"],
      properties: {
        category: {type: "string", enum: ["billing", "technical", "account"]},
        priority: {type: "integer", minimum: 1, maximum: 5}
      },
      additionalProperties: false
    }
    begin_marker = "<<<FL_OUT_BEGIN>>>"
    end_marker = "<<<FL_OUT_END>>>"
  }

  budget {
    max_attempts = 3
    max_output_tokens = 700
    max_total_output_tokens = 2000
    max_wall_seconds = 60
    max_feedback_chars = 1200
  }

  generation {
    temperature = 0
    top_p = 1
    seed = 17
    stop = ["<END>"]
    native_options = {reasoning_effort: "low"}
  }

  retry {
    include_previous_output = true
    include_failure_feedback = true
  }
}
```

`task` and `task_contract` are accepted as equivalent top-level declarations. The header name is optional; if both the header and `name =` are provided, they must match. `request` and `prompt` are aliases for the task request.

## 3. Lexical rules

- UTF-8 source text is supported.
- `#` and `//` begin comments outside strings and continue to end of line.
- Double-quoted and single-quoted strings are supported. Triple-double-quoted and triple-single-quoted strings preserve their contents for multiline prompts.
- Identifiers begin with a letter or underscore and may contain letters, digits, `_`, `.`, and `-`.
- Numbers are decimal integers or floating-point values with optional exponent notation.
- Literals: `true`, `false`, and `null`.
- Arrays use `[...]`; inline objects use `{key: value}`. Object keys may be identifiers or quoted strings.
- Blocks use `{ ... }`. Assignments use `=`. Commas or semicolons may separate fields; they are optional between block members when the next member starts on a new token.
- Duplicate keys are rejected. Unknown fields are rejected in the top-level task block and known nested blocks.
- No variable interpolation, environment expansion, includes, or code evaluation occurs.

## 4. Top-level fields

| Field | Type | Meaning |
|---|---|---|
| `version` | string/number | Contract version label; informational in v0.1 |
| `name` | string | Task name; can also be declared in the header |
| `driver` | string | Domain label used in prompts and custom validators |
| `objective` | string | One-sentence success objective |
| `request` / `prompt` | string | User-level instruction passed to the model |
| `system` | string | Additional application-supplied context; appended below the runtime contract |
| `invariants` | string array | Names of registered validators/property oracles |
| `metadata` | object | Application-owned descriptive metadata; not interpreted by core |
| `output` | block | Output format/schema/envelope |
| `budget` | block | Attempt, token, time and feedback budgets |
| `generation` | block | Generic sampling request and provider-specific options |
| `retry` | block | Repair prompt behaviour |
| `max_attempts` | integer | Shorthand for `budget.max_attempts` |
| `max_output_tokens` | integer | Shorthand for `budget.max_output_tokens` |

## 5. Nested blocks

### `output`

- `format`: one of `text`, `json`, `python`, `sql`, `cpp`.
- `schema`: object containing the FrameLang JSON Schema subset (see below).
- `validators`: string array of additional validator names.
- `begin_marker` and `end_marker`: both present or both absent. If present, only text between them is passed to validators. The default runtime also recognizes the legacy `<<<FL_OUT_BEGIN>>>` / `<<<FL_OUT_END>>>` envelope when no custom markers are configured.

Built-in validators are selected by format: JSON adds strict JSON parsing; Python adds syntax parsing; SQL adds static read-only checks. A supplied schema adds the schema validator. `non_empty` always runs first. Additional names come from `output.validators` and `invariants` in stable de-duplicated order.

### `budget`

| Field | Default | Validation / semantics |
|---|---:|---|
| `max_attempts` | 3 | Integer from 1 to 8 |
| `max_output_tokens` | 1200 | Positive per-call token request; provider may not honour it |
| `max_total_output_tokens` | 3600 | Positive aggregate usage ceiling; provider-reported tokens preferred, otherwise a byte/4 estimate is used |
| `max_wall_seconds` | 120 | Positive workflow deadline checked between calls and after each synchronous call; cannot interrupt a blocked adapter |
| `max_feedback_chars` | 1200 | Maximum validation-feedback / prior-candidate context appended to repair prompts |

### `generation`

- `temperature`: 0 through 2; default 0.
- `top_p`: greater than 0 through 1; default 1.
- `seed`: integer or null; default 20261221. The runtime offsets it by 17 for each retry. Reproducibility depends on model, provider, runtime, hardware and sampling implementation.
- `stop`: string array; provider support varies.
- `native_options`: object merged into adapter-specific request options. Use only keys documented by the selected provider. The OpenAI-compatible adapter prevents overriding protocol-owned `model`, `messages`, `max_tokens`, and `stream` keys; Ollama prevents overriding its core budget/sampling fields.

`native_options` is the explicit escape hatch for provider-specific controls. It is not portable between providers. In particular, there is no universal hidden-reasoning-token or `<think>` budget field. Transformers applications may separately attach the optional marker-aware `SoftThinkBudget` processor; it is not represented as a portable DSL field.

### `retry`

- `include_previous_output`: include a bounded prior candidate in repair prompts (default true).
- `include_failure_feedback`: include validator issue codes/messages in repair prompts (default true).

## 6. JSON Schema subset

Supported keywords: `type`, `enum`, `const`, `required`, `properties`, `items`, `minItems`, `maxItems`, `minLength`, `maxLength`, `minimum`, `maximum`, and `additionalProperties` (boolean or schema object).

Supported types: `object`, `array`, `string`, `integer`, `number`, `boolean`, and `null`. Booleans are not accepted as integers/numbers. JSON parsing rejects duplicate object keys and non-standard/non-finite numeric constants. Unsupported keywords are reported as validation failures rather than silently ignored. This is **not a complete implementation of the JSON Schema standard**; there is no `$ref`, `$defs`, `oneOf`, `anyOf`, `allOf`, `pattern`, `format`, or remote schema resolution in v0.1.

## 7. Parsing and errors

```python
from pathlib import Path
from framelang import parse_task

task = parse_task(Path("examples/quickstart.fl").read_text(encoding="utf-8"))
```

Syntax failures raise `DSLParseError` with a source line/column. Semantic or unknown-field failures raise `SpecValidationError`. Validation failures at runtime do not raise; they become structured `ValidationIssue` objects and can trigger a bounded repair attempt.

## 8. Compatibility and stability

The `task` / `task_contract` form and fields in this file define the v1 alpha syntax. Until 1.0, additive and corrective changes may occur. Consumers should pin the package version and keep `.fl` task files under version control. Do not interpret `version = "1"` as a promise of stable 1.x compatibility yet.
