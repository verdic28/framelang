"""Framework-neutral tool functions backing FrameLang's optional MCP server.

Kept separate from the MCP SDK so these functions remain testable with the
core package and do not add MCP as a runtime dependency.
"""
from __future__ import annotations

import os
import re
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from .adapters import OllamaAdapter, OpenAICompatibleAdapter
from .dsl import parse_task
from .errors import FrameLangError
from .runner import FrameLangEngine
from .validators import ValidatorRegistry

MAX_CONTRACT_BYTES = 32 * 1024
MAX_CANDIDATE_BYTES = 4 * 1024 * 1024
MAX_INPUT_BYTES = 64 * 1024


def validate_contract_tool(contract: str) -> dict[str, Any]:
    """Parse and summarize a .fl contract without calling a model."""
    _check_text(contract, "contract", MAX_CONTRACT_BYTES)
    task = parse_task(contract)
    return {
        "valid": True,
        "name": task.name,
        "driver": task.driver,
        "output_format": task.output.format,
        "invariants": list(task.invariants),
        "validators": list(task.output.validators),
        "budget": {
            "max_attempts": task.budget.max_attempts,
            "max_output_tokens": task.budget.max_output_tokens,
            "max_total_output_tokens": task.budget.max_total_output_tokens,
            "max_wall_seconds": task.budget.max_wall_seconds,
        },
        "note": "This validates the contract syntax and settings, not model output or task correctness.",
    }


def validate_output_tool(contract: str, candidate_output: str) -> dict[str, Any]:
    """Run deterministic FrameLang validators against a candidate produced elsewhere."""
    _check_text(contract, "contract", MAX_CONTRACT_BYTES)
    _check_text(candidate_output, "candidate_output", MAX_CANDIDATE_BYTES)
    task = parse_task(contract)
    report = ValidatorRegistry().validate(candidate_output, task)
    return {
        "ok": report.ok,
        "task_name": task.name,
        "output_format": task.output.format,
        "issues": [{"code": issue.code, "message": issue.message} for issue in report.issues],
        "details": dict(report.details),
        "disclaimer": "A passing result means only that the configured validators passed. It is not proof of universal correctness or security.",
    }


def model_status_tool() -> dict[str, Any]:
    """Report configured provider/model without ever returning credential values."""
    provider = os.getenv("FRAMELANG_PROVIDER", "ollama").strip().lower()
    model = os.getenv("FRAMELANG_MODEL", "qwen3:1.7b" if provider == "ollama" else "")
    base_url = os.getenv("FRAMELANG_BASE_URL", "http://127.0.0.1:11434" if provider == "ollama" else "")
    if provider == "openai-compatible":
        key_env = os.getenv("FRAMELANG_API_KEY_ENV", "FRAMELANG_API_KEY")
        configured = bool(os.getenv(key_env))
    elif provider == "ollama":
        key_env = None
        configured = True
    else:
        key_env = None
        configured = False
    return {
        "provider": provider,
        "model": model or None,
        "base_url": _safe_public_url(base_url) if base_url else None,
        "credentials_configured": configured,
        "credential_environment_variable": key_env,
        "supported_builtin_providers": ["ollama", "openai-compatible"],
        "note": "No API key or secret value is returned. Configure a custom ModelAdapter in Python for other providers.",
    }


def run_configured_model_tool(contract: str, user_input: str = "") -> dict[str, Any]:
    """Run a task using provider configuration supplied by the server operator.

    Model-controlled tool arguments cannot choose an arbitrary URL or API key
    variable; network destination and credentials come only from process env.
    """
    _check_text(contract, "contract", MAX_CONTRACT_BYTES)
    _check_text(user_input, "user_input", MAX_INPUT_BYTES)
    task = parse_task(contract)
    _enforce_tool_budgets(task)
    provider = os.getenv("FRAMELANG_PROVIDER", "ollama").strip().lower()
    model = os.getenv("FRAMELANG_MODEL", "qwen3:1.7b" if provider == "ollama" else "").strip()
    base_url = os.getenv("FRAMELANG_BASE_URL", "http://127.0.0.1:11434" if provider == "ollama" else "").strip()
    if not model:
        raise ValueError("FRAMELANG_MODEL must be configured by the server operator")
    if provider == "ollama":
        adapter = OllamaAdapter(host=base_url or "http://127.0.0.1:11434", model=model)
    elif provider == "openai-compatible":
        if not base_url:
            raise ValueError("FRAMELANG_BASE_URL must be configured for the openai-compatible provider")
        key_env = os.getenv("FRAMELANG_API_KEY_ENV", "FRAMELANG_API_KEY")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key_env):
            raise ValueError("FRAMELANG_API_KEY_ENV must be a valid environment-variable name")
        api_key = os.getenv(key_env)
        # Many local/private OpenAI-compatible endpoints do not require a key.
        # When a key is required, the operator supplies it in the server environment.
        adapter = OpenAICompatibleAdapter(base_url=base_url, model=model, api_key=api_key or None)
    else:
        raise ValueError("FRAMELANG_PROVIDER must be 'ollama' or 'openai-compatible'")
    result = FrameLangEngine(adapter, request_timeout_seconds=60.0).run(task, user_input or None).to_dict()
    # A provider may echo request headers/secrets in an error body. Never return
    # the configured credential to the calling assistant, even in diagnostics.
    if provider == "openai-compatible":
        secret = os.getenv(os.getenv("FRAMELANG_API_KEY_ENV", "FRAMELANG_API_KEY"))
        if secret:
            result = _redact_value(result, secret)
    return result


def _safe_public_url(value: str) -> str:
    """Remove URL user-info, query and fragment before returning config status."""
    try:
        parsed = urlsplit(value)
        if not parsed.scheme or not parsed.hostname:
            return "[configured URL]"
        host = parsed.hostname
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = f":{parsed.port}" if parsed.port is not None else ""
        return urlunsplit((parsed.scheme, host + port, parsed.path, "", ""))
    except ValueError:
        return "[configured URL]"


def _redact_value(value: Any, secret: str) -> Any:
    if isinstance(value, str):
        return value.replace(secret, "[REDACTED]")
    if isinstance(value, list):
        return [_redact_value(item, secret) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item, secret) for item in value)
    if isinstance(value, dict):
        return {key: _redact_value(item, secret) for key, item in value.items()}
    return value


def _check_text(value: str, label: str, max_bytes: int) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    if len(value.encode("utf-8")) > max_bytes:
        raise ValueError(f"{label} exceeds the {max_bytes}-byte MCP tool limit")


def _enforce_tool_budgets(task) -> None:
    limits = task.budget
    if limits.max_attempts > 3:
        raise ValueError("MCP run safety limit: max_attempts cannot exceed 3")
    if limits.max_output_tokens > 2000:
        raise ValueError("MCP run safety limit: max_output_tokens cannot exceed 2000")
    if limits.max_total_output_tokens > 6000:
        raise ValueError("MCP run safety limit: max_total_output_tokens cannot exceed 6000")
    if limits.max_wall_seconds > 120:
        raise ValueError("MCP run safety limit: max_wall_seconds cannot exceed 120 seconds")
