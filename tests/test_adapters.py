import json
from framelang.adapters import GenerationRequest, GenerationResponse, OpenAICompatibleAdapter, OllamaAdapter
from framelang.errors import AdapterError

class FakeResponse:
    def __init__(self, payload): self.payload = payload
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def read(self, n=-1): return json.dumps(self.payload).encode()

def req(**kwargs):
    base = dict(system_prompt="s", user_prompt="u", max_output_tokens=20, temperature=0.1, top_p=0.9, timeout_seconds=2)
    base.update(kwargs)
    return GenerationRequest(**base)

def test_openai_compatible_response_parsing(monkeypatch):
    payload = {"model":"demo", "choices":[{"message":{"content":"hello"}, "finish_reason":"stop"}], "usage":{"prompt_tokens":3,"completion_tokens":2}}
    def fake_urlopen(request, timeout):
        body = json.loads(request.data)
        assert body["messages"][1]["content"] == "u"
        return FakeResponse(payload)
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    result = OpenAICompatibleAdapter("http://localhost:9999/v1", "demo").generate(req())
    assert result.text == "hello" and result.output_tokens == 2

def test_openai_native_options_cannot_override_contract(monkeypatch):
    adapter = OpenAICompatibleAdapter("http://localhost:9999/v1", "demo")
    try:
        adapter.generate(req(native_options={"messages": []}))
    except AdapterError as exc:
        assert "cannot override" in str(exc)
    else:
        raise AssertionError("reserved field override was accepted")

def test_ollama_rejects_budget_override():
    adapter = OllamaAdapter(model="demo")
    try:
        adapter.generate(req(native_options={"num_predict": 999999}))
    except AdapterError as exc:
        assert "cannot override" in str(exc)
    else:
        raise AssertionError("budget override was accepted")


def test_generation_request_rejects_non_positive_budget_and_timeout():
    import pytest
    with pytest.raises(ValueError, match="positive integer"):
        GenerationRequest("s", "u", max_output_tokens=0)
    with pytest.raises(ValueError, match="timeout_seconds"):
        GenerationRequest("s", "u", timeout_seconds=0)

def test_generation_response_rejects_negative_usage():
    import pytest
    with pytest.raises(ValueError, match="non-negative integer"):
        GenerationResponse("ok", output_tokens=-1)
