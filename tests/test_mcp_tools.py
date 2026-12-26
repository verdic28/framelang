from __future__ import annotations

import pytest

from framelang.mcp_tools import (
    model_status_tool,
    run_configured_model_tool,
    validate_contract_tool,
    validate_output_tool,
)

CONTRACT = '''task "mcp-json-demo" {
  driver = "json"
  request = "Return an object with answer and confidence."
  output {
    format = "json"
    schema = {type: "object", required: ["answer", "confidence"], properties: {answer: {type: "string"}, confidence: {type: "number", minimum: 0, maximum: 1}}, additionalProperties: false}
  }
  budget { max_attempts = 2; max_output_tokens = 200; max_total_output_tokens = 400; max_wall_seconds = 30 }
}'''


def test_validate_contract_returns_model_free_summary():
    result = validate_contract_tool(CONTRACT)
    assert result["valid"] is True
    assert result["name"] == "mcp-json-demo"
    assert result["budget"]["max_attempts"] == 2


def test_validate_output_accepts_contract_compliant_candidate():
    result = validate_output_tool(CONTRACT, '{"answer":"42","confidence":0.9}')
    assert result["ok"] is True
    assert result["issues"] == []


def test_validate_output_reports_specific_schema_failures():
    result = validate_output_tool(CONTRACT, '{"answer":42,"extra":true}')
    assert result["ok"] is False
    codes = {item["code"] for item in result["issues"]}
    assert "schema_type" in codes
    assert "schema_required" in codes
    assert "schema_additional_property" in codes


def test_model_status_does_not_expose_secret(monkeypatch):
    monkeypatch.setenv("FRAMELANG_PROVIDER", "openai-compatible")
    monkeypatch.setenv("FRAMELANG_MODEL", "example-model")
    monkeypatch.setenv("FRAMELANG_BASE_URL", "https://provider.example/v1")
    monkeypatch.setenv("FRAMELANG_API_KEY", "do-not-return-this")
    result = model_status_tool()
    assert result["credentials_configured"] is True
    assert "do-not-return-this" not in repr(result)
    assert "api_key" not in result


def test_mcp_run_refuses_unknown_provider(monkeypatch):
    monkeypatch.setenv("FRAMELANG_PROVIDER", "unknown")
    monkeypatch.setenv("FRAMELANG_MODEL", "some-model")
    with pytest.raises(ValueError, match="FRAMELANG_PROVIDER"):
        run_configured_model_tool(CONTRACT)


def test_mcp_run_enforces_max_budget_before_provider_call(monkeypatch):
    monkeypatch.setenv("FRAMELANG_PROVIDER", "ollama")
    monkeypatch.setenv("FRAMELANG_MODEL", "qwen3:1.7b")
    oversized = CONTRACT.replace("max_output_tokens = 200", "max_output_tokens = 50000")
    with pytest.raises(ValueError, match="max_output_tokens"):
        run_configured_model_tool(oversized)


def test_mcp_contract_size_limit():
    with pytest.raises(ValueError, match="contract exceeds"):
        validate_contract_tool("x" * 33000)


def test_mcp_candidate_size_limit():
    with pytest.raises(ValueError, match="candidate_output exceeds"):
        validate_output_tool(CONTRACT, "x" * (4 * 1024 * 1024 + 1))


def test_mcp_server_registers_descriptive_tools_without_starting_transport(monkeypatch):
    import sys
    import types

    class FakeServer:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            self.tools = {}
            self.tool_annotations = {}

        def tool(self, *, annotations=None):
            def register(function):
                self.tools[function.__name__] = function
                self.tool_annotations[function.__name__] = annotations
                return function
            return register

    mcp_package = types.ModuleType("mcp")
    mcp_package.__path__ = []
    mcp_server_module = types.ModuleType("mcp.server")
    mcp_server_module.MCPServer = FakeServer
    monkeypatch.setitem(sys.modules, "mcp", mcp_package)
    monkeypatch.setitem(sys.modules, "mcp.server", mcp_server_module)

    from framelang.mcp_server import build_server

    server = build_server()
    assert server.args == ("FrameLang",)
    assert server.kwargs["version"] == "0.1.5"
    assert set(server.tools) == {
        "framelang_validate_contract",
        "framelang_validate_output",
        "framelang_model_status",
        "framelang_run",
    }
    assert server.tools["framelang_validate_contract"](CONTRACT)["valid"] is True
    read_only = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
    external_call = {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True}
    assert server.tool_annotations == {
        "framelang_validate_contract": read_only,
        "framelang_validate_output": read_only,
        "framelang_model_status": read_only,
        "framelang_run": external_call,
    }


def test_model_status_strips_url_userinfo_query_and_fragment(monkeypatch):
    monkeypatch.setenv("FRAMELANG_PROVIDER", "openai-compatible")
    monkeypatch.setenv("FRAMELANG_MODEL", "example-model")
    monkeypatch.setenv("FRAMELANG_BASE_URL", "https://user:pass@provider.example/v1?token=secret#fragment")
    monkeypatch.setenv("FRAMELANG_API_KEY", "api-secret")
    result = model_status_tool()
    assert result["base_url"] == "https://provider.example/v1"
    assert "pass" not in repr(result)
    assert "token=secret" not in repr(result)
    assert "api-secret" not in repr(result)
