<div align="center">

# FrameLang

### Make model outputs contract-driven, testable, bounded and repairable.

**Write the task once. Plug in a model. Validate before accepting the answer.**

[![CI](https://github.com/verdic28/framelang/actions/workflows/ci.yml/badge.svg)](https://github.com/verdic28/framelang/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-alpha-orange)](CHANGELOG.md)

</div>

FrameLang is a declarative language plus a Python runtime that steers the workflow around an AI model: it defines task contracts, controls bounded retries, extracts candidate output, applies deterministic validators/property oracles, and records an audit trail. The model is replaceable; the contract and verification logic remain in your application.

> **The model matters.** All else equal, a stronger model usually gives the workflow a higher output-quality ceiling. FrameLang cannot manufacture capabilities the selected model does not have, and a stronger model still does not guarantee correctness. The runtime decides whether an answer satisfies the contract—not whether the model sounds confident.

**Precision:** FrameLang makes orchestration and acceptance rules deterministic. It cannot make every LLM's token generation deterministic, force hidden reasoning to stop on every provider, or guarantee zero hallucinations. Provider-specific decoding controls remain adapter-specific.

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -e .
python examples/quickstart.py
```

No GPU, API key, network access, or model download is needed for the mock quickstart. It demonstrates parsing, output envelopes, JSON/schema checks and the runtime; it is not an AI quality benchmark.

```bash
python -m pip install -e ".[dev]"
pytest -q
framelang validate examples/quickstart.fl
```

## Design

```text
.fl contract -> parser -> prompt compiler -> model adapter
                                      ^             |
                                      |             v
                               bounded repair <- candidate output
                                      |             |
                                      v             v
                               deterministic validators
                                      |
                            accepted / rejected + ledger
```

The model-agnostic boundary is the `ModelAdapter` protocol. Included integrations cover a Python callable, OpenAI-compatible chat-completions endpoints, Ollama, and pre-loaded Hugging Face Transformers models. Integrate another model by implementing the small adapter protocol; FrameLang does not require a specific vendor SDK in its core.

### What is deterministic—and what is not?

| Layer | Guarantee |
|---|---|
| Contract parsing and validation | Deterministic for identical input and runtime version |
| Prompt construction and retry policy | Deterministic for identical task, settings and feedback |
| Validators and configured property oracles | Deterministic when their implementations are deterministic |
| Hash-chained audit records | Tamper-evident for covered records; not a signed or externally anchored log |
| LLM generation | Not necessarily deterministic; provider, model, seed and runtime dependent |
| Model quality | Depends on the model, prompt, task and available context |

## Optional thinking-token budget

`SoftThinkBudget` is an opt-in Hugging Face/Transformers decoding hook for models whose tokenizer and generation stream expose compatible `<think>` and `</think>` tokens. It does not apply to arbitrary API-only models or hidden reasoning channels. See [the adapter documentation](docs/ARCHITECTURE.md).

## Evidence from the supplied v10.1 audit

The repository preserves the original v10.0/v10.1 scripts, machine-readable result files, ledgers, report and progression chart. The supplied v10.1 Qwen3-8B audit reports 9/12 hidden-grader passes (75%) versus 6/12 for Raw System-1 and 4/12 for capped Raw System-2. It reports zero thinking hangs on those 12 tasks. This is a small, single-model experiment—not an independent validation of the packaged runtime or a universal performance claim. Three tasks still failed; the paired comparison against Raw System-2 reports p=0.0625. Review [the benchmark notes](benchmarks/README.md), [v10.0 report](benchmarks/results/V10_0_REPORT.md), and [v10.1 report](benchmarks/results/V10_1_REPORT.md) before interpreting the numbers.

## Repository map

- `src/framelang/`: DSL, contract models, prompt compilation, runner, validators, security checks, ledger, CLI and adapters.
- `tests/`: CPU-only tests; no model downloads or GPU required.
- `examples/`: local quickstart and adapter examples.
- `docs/`: language specification, architecture and security model.
- `benchmarks/`: preserved experiment scripts, results, reports and evidence-review notebook.
- `platforms/`: Hugging Face Space and Kaggle deployment materials.
- `community/`: launch copy and community guidelines.

## Security boundaries

Static checks are defense-in-depth, not a sandbox. Never execute model-generated Python/C++ or run untrusted SQL directly on a production system. Use a real OS/container sandbox with resource limits, restricted filesystem/network access and disposable credentials. See [SECURITY.md](SECURITY.md) and [docs/SECURITY.md](docs/SECURITY.md).

## Contributing and support

Issues and pull requests are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [SUPPORT.md](SUPPORT.md). For security issues, follow [SECURITY.md](SECURITY.md) rather than posting exploit details publicly.

## License

MIT. See [LICENSE](LICENSE).
