"""CPU-only tests for the optional native Gemini adapter (no API key/network)."""
from __future__ import annotations
from types import SimpleNamespace

import pytest

from framelang.adapters.base import GenerationRequest
from framelang.adapters.gemini import GeminiAdapter
from framelang.errors import AdapterError, NonRetryableAdapterError


class FakeClient:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []
        self.models = self

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


def test_gemini_adapter_maps_frame_lang_request_and_usage_metadata():
    response = SimpleNamespace(
        text='{"ok":true}',
        model_version="gemini-test-model",
        response_id="resp-1",
        usage_metadata=SimpleNamespace(
            prompt_token_count=12, candidates_token_count=7,
            total_token_count=25, thoughts_token_count=6,
            cached_content_token_count=None,
        ),
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(value="STOP"), content=SimpleNamespace(parts=[SimpleNamespace(text="{\"ok\":true}", thought=False), SimpleNamespace(text="hidden thought", thought=True)]))],
    )
    client = FakeClient(response=response)
    adapter = GeminiAdapter("gemini-test-model", client=client, config_factory=dict)
    request = GenerationRequest(
        system_prompt="be precise", user_prompt="return JSON", max_output_tokens=64,
        temperature=0.2, top_p=0.9, seed=42, stop=("END",),
        native_options={"thinking_config": {"thinking_budget": 128}},
    )
    result = adapter.generate(request)
    assert result.text == '{"ok":true}'
    assert result.model == "gemini-test-model"
    assert result.input_tokens == 12
    assert result.output_tokens == 13
    assert result.metadata["candidate_output_tokens"] == 7
    assert result.finish_reason == "STOP"
    assert result.metadata["thoughts_token_count"] == 6
    sent = client.calls[0]
    assert sent["model"] == "gemini-test-model"
    assert sent["contents"] == "return JSON"
    assert sent["config"]["system_instruction"] == "be precise"
    assert sent["config"]["max_output_tokens"] == 64
    assert sent["config"]["seed"] == 42
    assert sent["config"]["stop_sequences"] == ["END"]
    assert sent["config"]["thinking_config"]["thinking_budget"] == 128


def test_gemini_max_tokens_empty_response_is_returned_for_runtime_validation():
    response = SimpleNamespace(
        text=None,
        model_version="gemini-test-model",
        usage_metadata=SimpleNamespace(prompt_token_count=5, candidates_token_count=0, total_token_count=5),
        candidates=[SimpleNamespace(finish_reason="MAX_TOKENS", content=SimpleNamespace(parts=[SimpleNamespace(text="", thought=False)]))],
    )
    adapter = GeminiAdapter("gemini-test-model", client=FakeClient(response=response), config_factory=dict)
    result = adapter.generate(GenerationRequest("system", "user"))
    assert result.text == ""
    assert result.finish_reason == "MAX_TOKENS"
    assert result.output_tokens == 0


def test_gemini_permanent_http_error_is_non_retryable_and_redacts_api_key():
    client = FakeClient(error=RuntimeError("HTTP 404 invalid credential SECRET"))
    client.error.code = 404
    adapter = GeminiAdapter("missing-model", api_key="SECRET", client=client, config_factory=dict)
    with pytest.raises(NonRetryableAdapterError) as caught:
        adapter.generate(GenerationRequest("system", "user"))
    assert "SECRET" not in str(caught.value)
    assert "[REDACTED]" in str(caught.value)


def test_gemini_rate_limit_is_retryable():
    error = RuntimeError("HTTP 429 rate limit")
    error.code = 429
    adapter = GeminiAdapter("gemini-test-model", client=FakeClient(error=error), config_factory=dict)
    with pytest.raises(AdapterError) as caught:
        adapter.generate(GenerationRequest("system", "user"))
    assert not isinstance(caught.value, NonRetryableAdapterError)


def test_gemini_native_options_cannot_override_contract_fields():
    client = FakeClient(response=SimpleNamespace(text="ok"))
    adapter = GeminiAdapter("gemini-test-model", client=client, config_factory=dict)
    request = GenerationRequest("system", "user", native_options={"max_output_tokens": 99999})
    with pytest.raises(AdapterError, match="cannot override"):
        adapter.generate(request)
    assert not client.calls


def test_gemini_thought_parts_are_not_included_in_candidate_output():
    response = SimpleNamespace(
        text="visible + hidden", model_version="gemini-test-model",
        usage_metadata=SimpleNamespace(prompt_token_count=4, candidates_token_count=3, total_token_count=12, thoughts_token_count=5),
        candidates=[SimpleNamespace(
            finish_reason="STOP",
            content=SimpleNamespace(parts=[
                SimpleNamespace(text="visible", thought=False),
                SimpleNamespace(text="hidden", thought=True),
            ]),
        )],
    )
    adapter = GeminiAdapter("gemini-test-model", client=FakeClient(response=response), config_factory=dict)
    result = adapter.generate(GenerationRequest("system", "user"))
    assert result.text == "visible"
    assert result.output_tokens == 8  # candidates + thoughts for budget accounting


def test_google_genai_sdk_config_shape_when_optional_sdk_is_installed():
    google_genai = pytest.importorskip("google.genai")
    from google.genai import types
    assert google_genai is not None
    response = SimpleNamespace(
        text="hello", model_version="gemini-sdk-shape-test",
        usage_metadata=SimpleNamespace(prompt_token_count=3, candidates_token_count=2, total_token_count=5),
        candidates=[SimpleNamespace(finish_reason="STOP")],
    )
    client = FakeClient(response=response)
    adapter = GeminiAdapter("gemini-sdk-shape-test", client=client, config_factory=types.GenerateContentConfig)
    result = adapter.generate(GenerationRequest(
        "system", "user", max_output_tokens=32, temperature=0.1, top_p=0.95, seed=7, stop=("DONE",)
    ))
    assert result.text == "hello"
    assert result.output_tokens == 2
    config = client.calls[0]["config"]
    assert config.max_output_tokens == 32
    assert config.system_instruction == "system"
    assert config.stop_sequences == ["DONE"]
