# Contributing to FrameLang

Thank you for considering a contribution. FrameLang is an alpha project; its DSL, adapter contracts and validator behaviour may change before a stable 1.0 release.

## Before opening a pull request

1. Search existing Issues and Discussions to avoid duplicate work.
2. For a behaviour change, include a focused regression test.
3. For a new adapter, document which request fields the backend honours, ignores or maps approximately.
4. For a validator, include passing cases, failing cases, boundary cases and known bypasses. Do not label a heuristic as a security boundary or a general proof.
5. For benchmark claims, provide raw machine-readable results, task definitions, exact model identifiers/revisions, decoding parameters, hardware, software versions, seeds, hidden-grader methodology and negative results. Separate reproduced numbers from historical results.

## Development setup

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
framelang validate examples/quickstart.fl
python examples/quickstart.py
python -m build
python -m twine check dist/*
```

The required test suite is CPU-only and does not download model weights or contact provider APIs. Provider integration tests should use mocked HTTP responses; live-model tests belong in separately labelled optional benchmarks.

## Design principles

- The DSL is configuration, never executable Python.
- Keep the base package dependency-light and adapters isolated.
- Fail closed on malformed contracts, provider responses and validator configuration.
- Keep retries bounded and give precise, machine-readable failure feedback.
- Do not silently claim an unsupported provider option is enforced.
- Avoid recording secrets, raw prompts or full candidate output in audit ledgers by default.
- Keep determinism claims scoped to FrameLang's own control flow and acceptance logic.
- Prefer small composable changes over broad rewrites.

## Pull requests

Use the pull-request template. Explain the problem, design trade-offs, compatibility impact, tests run and limitations. A passing CI run is required before merge. Maintainers may ask for revisions or decline a change that weakens safety or evidence quality.
