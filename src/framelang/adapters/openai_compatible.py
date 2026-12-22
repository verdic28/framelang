"""Minimal OpenAI-compatible Chat Completions adapter using only the stdlib."""
from __future__ import annotations
import json
import time
import urllib.error
import urllib.request
from typing import Any, Mapping
from .base import GenerationRequest, GenerationResponse
from ..errors import AdapterError, NonRetryableAdapterError

_MAX_RESPONSE_BYTES = 8 * 1024 * 1024

class OpenAICompatibleAdapter:
    """Connect to an OpenAI-compatible ``/v1/chat/completions`` endpoint.

    Compatibility varies by provider. Unsupported fields may need to be omitted
    or passed using ``native_options``. This adapter never guesses provider URLs.
    """
    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 timeout_seconds: float = 60.0, headers: Mapping[str, str] | None = None):
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must be an explicit http:// or https:// URL")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty model identifier")
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.base_url = base_url.rstrip("/")
        self._model = model
        self.api_key = api_key
        self.timeout_seconds = float(timeout_seconds)
        self.headers = dict(headers or {})

    @property
    def model_name(self) -> str:
        return self._model

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "max_tokens": request.max_output_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "stream": False,
        }
        if request.seed is not None:
            body["seed"] = request.seed
        if request.stop:
            body["stop"] = list(request.stop)
        reserved = {"model", "messages", "max_tokens", "max_completion_tokens", "max_output_tokens", "stream", "temperature", "top_p", "seed", "stop", "n"}
        conflicts = reserved.intersection(request.native_options)
        if conflicts:
            raise NonRetryableAdapterError(
                f"native_options cannot override protocol fields: {', '.join(sorted(conflicts))}"
            )
        body.update(dict(request.native_options))
        headers = {"Content-Type": "application/json", "Accept": "application/json", **self.headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=data, headers=headers, method="POST")
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=min(request.timeout_seconds, self.timeout_seconds)) as response:
                raw = response.read(_MAX_RESPONSE_BYTES + 1)
                if len(raw) > _MAX_RESPONSE_BYTES:
                    raise AdapterError("provider response exceeded 8 MiB safety limit")
            payload = json.loads(raw.decode("utf-8"))
            choice = payload["choices"][0]
            message = choice["message"]
            content = message.get("content", "")
            if isinstance(content, list):
                # Some compatible APIs return typed content blocks.
                content = "\n".join(str(x.get("text", "")) for x in content if isinstance(x, dict))
            if not isinstance(content, str):
                raise ValueError("assistant message content is not text")
            usage = payload.get("usage") or {}
            return GenerationResponse(
                text=content, model=str(payload.get("model", self._model)),
                input_tokens=_int_or_none(usage.get("prompt_tokens")),
                output_tokens=_int_or_none(usage.get("completion_tokens")),
                latency_seconds=time.perf_counter() - started,
                finish_reason=choice.get("finish_reason"),
                metadata={"provider_id": payload.get("id")},
            )
        except AdapterError:
            raise
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read(2048).decode("utf-8", "replace")
            except Exception:
                detail = "<response unavailable>"
            if self.api_key:
                detail = detail.replace(self.api_key, "[REDACTED]")
            message = f"HTTP {exc.code} from compatible endpoint: {detail[:500]}"
            if exc.code in {400, 401, 403, 404, 405, 413, 415, 422}:
                raise NonRetryableAdapterError(message) from exc
            raise AdapterError(message) from exc
        except urllib.error.URLError as exc:
            raise AdapterError(f"could not reach compatible endpoint: {exc.reason}") from exc
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise AdapterError(f"invalid provider response: {type(exc).__name__}: {exc}") from exc

def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        parsed = int(value) if value is not None else None
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if parsed is not None and parsed >= 0 else None
