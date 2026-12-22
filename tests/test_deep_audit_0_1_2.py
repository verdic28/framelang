"""Regression tests for novel edge cases discovered in the independent 0.1.2 audit."""
from __future__ import annotations

import io
import json
import threading
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from framelang import FrameLangEngine, parse_task
from framelang.adapters import GenerationRequest, GenerationResponse
from framelang.adapters.callable import CallableAdapter
from framelang.adapters.gemini import GeminiAdapter, _safe_int as gemini_safe_int
from framelang.adapters.ollama import OllamaAdapter, _safe_int as ollama_safe_int
from framelang.adapters.openai_compatible import OpenAICompatibleAdapter, _int_or_none
from framelang.errors import DSLParseError, NonRetryableAdapterError, SpecValidationError
from framelang.ledger import AuditLedger
from framelang.prompts import extract_output
from framelang.validators import FunctionValidator, NonEmptyValidator, ReadOnlySQLValidator, ValidatorRegistry
from framelang.runner import _resolve_output_tokens


def _sql_task():
    return parse_task('task "sql" { request = "read-only query"; output { format = "sql" } }')


def test_sql_backslash_quote_does_not_hide_statement_terminator():
    # ANSI SQL / PostgreSQL standard_conforming_strings: backslash does not
    # escape the single quote. The destructive statement must remain visible.
    attack = r"SELECT '\'; DROP TABLE users; --'"
    report = ReadOnlySQLValidator().validate(attack, _sql_task())
    assert not report.ok
    assert {issue.code for issue in report.issues} & {"sql_mutation_keyword", "sql_multiple_statements", "sql_lexical_error"}


def test_audit_ledger_serializes_concurrent_threads_on_one_instance(tmp_path):
    ledger = AuditLedger(tmp_path / "concurrent.jsonl")
    thread_count = 8
    per_thread = 30

    def append_from_thread(thread_id: int):
        for index in range(per_thread):
            ledger.append("parallel", f"task-{thread_id}", f"event-{index}")

    with ThreadPoolExecutor(max_workers=thread_count) as pool:
        list(pool.map(append_from_thread, range(thread_count)))

    ok, count, _ = ledger.verify()
    assert ok
    assert count == thread_count * per_thread
    assert ledger.count == count


def test_reported_zero_tokens_for_nonempty_output_falls_back_to_estimate():
    response = GenerationResponse(text='{"payload":"' + ("x" * 4000) + '"}', output_tokens=0)
    used, estimated = _resolve_output_tokens(response)
    assert estimated
    assert used > 50

    task = parse_task('task "zero-token" { request = "return JSON"; output { format = "json" }; budget { max_attempts = 1; max_output_tokens = 50; max_total_output_tokens = 100 } }')
    result = FrameLangEngine(CallableAdapter(lambda _request: response)).run(task)
    assert not result.passed
    assert result.token_count_is_estimate
    assert "per_call_token_budget_exceeded" in {issue.code for issue in result.validation.issues}


def test_openai_compatible_http_error_redacts_api_key(monkeypatch):
    secret = "sk-test-do-not-leak"
    adapter = OpenAICompatibleAdapter("https://example.invalid/v1", "model", api_key=secret)

    def fail(*_args, **_kwargs):
        raise urllib.error.HTTPError(
            "https://example.invalid/v1/chat/completions", 401, "unauthorized", {},
            io.BytesIO(f"invalid credential {secret}".encode()),
        )

    monkeypatch.setattr("urllib.request.urlopen", fail)
    with pytest.raises(NonRetryableAdapterError) as caught:
        adapter.generate(GenerationRequest("system", "user"))
    assert secret not in str(caught.value)
    assert "[REDACTED]" in str(caught.value)


def test_ollama_length_done_reason_is_propagated(monkeypatch):
    payload = {
        "model": "qwen-test", "done": True, "done_reason": "length",
        "message": {"content": "{\"partial\":"},
        "prompt_eval_count": 10, "eval_count": 12,
    }

    class FakeResponse:
        def __enter__(self): return self
        def __exit__(self, *_args): return False
        def read(self, *_args): return json.dumps(payload).encode()

    monkeypatch.setattr("urllib.request.urlopen", lambda *_a, **_k: FakeResponse())
    result = OllamaAdapter(model="qwen-test").generate(GenerationRequest("system", "user"))
    assert result.finish_reason == "length"


@pytest.mark.parametrize("nested", [70, 1500])
def test_dsl_excessive_nesting_is_reported_as_dsl_parse_error(nested):
    source = 'task "deep" { request = "x"; metadata = ' + ("[" * nested) + "0" + ("]" * nested) + " }"
    with pytest.raises(DSLParseError, match="nesting depth"):
        parse_task(source)


def test_dsl_huge_integer_does_not_leak_python_int_conversion_error():
    source = 'task "huge" { request = "x"; metadata = {value: ' + ("9" * 5000) + "} }"
    with pytest.raises(DSLParseError, match="integer literal"):
        parse_task(source)


def test_dsl_rejects_overflowing_float_literal():
    with pytest.raises(SpecValidationError, match="non-finite"):
        parse_task('task "overflow" { request = "x"; metadata = {value: 1e500} }')


@pytest.mark.parametrize("key,value", [("max_attempts", 2), ("max_output_tokens", 200)])
def test_dsl_rejects_conflicting_top_level_and_budget_fields(key, value):
    source = f'task "conflict" {{ request = "x"; {key} = {value}; budget {{ {key} = {value + 1} }} }}'
    with pytest.raises(DSLParseError, match="conflicting top-level and budget"):
        parse_task(source)


def test_extraction_strips_utf8_bom_before_and_after_output_marker():
    task = parse_task('task "bom" { request = "json"; output { format = "json"; begin_marker = "BEGIN"; end_marker = "END" } }')
    result = extract_output(" \ufeffBEGIN \ufeff{\"ok\":true}END", task)
    assert result.ok
    assert json.loads(result.text) == {"ok": True}


def test_reserved_openai_native_option_is_non_retryable():
    adapter = OpenAICompatibleAdapter("https://example.invalid/v1", "model")
    request = GenerationRequest("system", "user", native_options={"max_tokens": 999})
    with pytest.raises(NonRetryableAdapterError):
        adapter.generate(request)


def test_reserved_ollama_native_option_is_non_retryable():
    adapter = OllamaAdapter(model="qwen-test")
    request = GenerationRequest("system", "user", native_options={"num_predict": 999})
    with pytest.raises(NonRetryableAdapterError):
        adapter.generate(request)


def test_reserved_gemini_native_option_is_non_retryable():
    client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **_kwargs: None))
    adapter = GeminiAdapter("gemini-test", client=client, config_factory=dict)
    with pytest.raises(NonRetryableAdapterError):
        adapter.generate(GenerationRequest("system", "user", native_options={"max_output_tokens": 999}))


def test_gemini_prompt_safety_block_is_non_retryable():
    response = SimpleNamespace(
        prompt_feedback=SimpleNamespace(block_reason=SimpleNamespace(name="SAFETY", value="SAFETY")),
        candidates=[], text="", usage_metadata=None,
    )
    client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **_kwargs: response))
    adapter = GeminiAdapter("gemini-test", client=client, config_factory=dict)
    with pytest.raises(NonRetryableAdapterError, match="safety policy"):
        adapter.generate(GenerationRequest("system", "unsafe prompt"))


def test_gemini_candidate_safety_block_is_non_retryable():
    response = SimpleNamespace(
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="SAFETY", value="SAFETY"))],
        text="", usage_metadata=None,
    )
    client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **_kwargs: response))
    adapter = GeminiAdapter("gemini-test", client=client, config_factory=dict)
    with pytest.raises(NonRetryableAdapterError, match="safety policy"):
        adapter.generate(GenerationRequest("system", "blocked"))


def test_gemini_adapter_factory_receives_per_call_timeout():
    observed = []
    response = SimpleNamespace(
        candidates=[SimpleNamespace(finish_reason="STOP", content=SimpleNamespace(parts=[SimpleNamespace(text="ok", thought=False)]))],
        text="ok", usage_metadata=None, model_version="gemini-test",
    )
    client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **_kwargs: response))

    def factory(timeout_seconds):
        observed.append(timeout_seconds)
        return client

    adapter = GeminiAdapter("gemini-test", client_factory=factory, config_factory=dict)
    adapter.generate(GenerationRequest("system", "user", timeout_seconds=0.25))
    assert observed == [0.25]


@pytest.mark.parametrize("value", [-1, -5, True, "not-a-number"])
def test_all_provider_token_parsers_normalize_invalid_negative_counts(value):
    assert _int_or_none(value) is None
    assert ollama_safe_int(value) is None
    assert gemini_safe_int(value) is None


def test_nonempty_validator_mutation_is_killed():
    task = parse_task('task "nonempty" { request = "respond" }')
    report = NonEmptyValidator().validate("   ", task)
    assert not report.ok
    assert "empty_output" in {issue.code for issue in report.issues}


def test_custom_validator_registry_runs_user_supplied_oracle():
    task = parse_task('task "oracle" { request = "respond"; invariants = ["must-contain-approved"] }')
    registry = ValidatorRegistry([FunctionValidator(
        "must-contain-approved", lambda output, _task: output.strip() == "approved"
    )])
    assert registry.validate("approved", task).ok
    assert not registry.validate("unapproved", task).ok


def test_ledger_verifier_checks_sequence_and_previous_hash_links(tmp_path):
    ledger = AuditLedger(tmp_path / "sequence.jsonl")
    ledger.append("one", "task", "first")
    ledger.append("two", "task", "second")
    records = [json.loads(line) for line in ledger.path.read_text().splitlines()]

    wrong_sequence = [dict(item) for item in records]
    wrong_sequence[1]["seq"] = 3
    # Recompute the entry hash so the sequence invariant is the failing check.
    from framelang.ledger import _canonical
    import hashlib
    unsigned = dict(wrong_sequence[1]); unsigned.pop("entry_hash")
    wrong_sequence[1]["entry_hash"] = hashlib.sha256(_canonical(unsigned)).hexdigest()
    assert ledger.verify()[0]  # original ledger remains intact
    from framelang.ledger import verify_lines
    assert "sequence mismatch" in verify_lines([json.dumps(x) for x in wrong_sequence])[2]

    broken_link = [dict(item) for item in records]
    broken_link[1]["prev_hash"] = "f" * 64
    unsigned = dict(broken_link[1]); unsigned.pop("entry_hash")
    broken_link[1]["entry_hash"] = hashlib.sha256(_canonical(unsigned)).hexdigest()
    assert "broken previous-hash link" in verify_lines([json.dumps(x) for x in broken_link])[2]


def test_retry_seed_changes_deterministically_between_attempts():
    seeds = []
    task = parse_task('task "seed" { request = "respond"; generation { seed = 100 }; budget { max_attempts = 2 } }')

    def model(request):
        seeds.append(request.seed)
        return GenerationResponse("", output_tokens=0)

    FrameLangEngine(CallableAdapter(model)).run(task)
    assert seeds == [100, 117]
