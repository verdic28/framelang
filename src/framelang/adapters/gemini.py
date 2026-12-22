"""Optional native Google Gemini adapter using the official ``google-genai`` SDK.

Install with ``pip install 'framelang-ai[gemini]'``. The adapter reads
``GEMINI_API_KEY`` through the SDK by default and never logs credentials.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Mapping

from .base import GenerationRequest, GenerationResponse
from ..errors import AdapterError, NonRetryableAdapterError


class GeminiAdapter:
    """Call Gemini through Google's official Python Gen AI SDK.

    ``native_options`` are forwarded to ``GenerateContentConfig`` for provider-
    specific options such as ``thinking_config``. Protocol-owned fields cannot be
    overridden. A caller-supplied client/config factory is useful for tests and
    advanced client lifecycle management.
    """

    _CONFIG_FIELDS = {
        "system_instruction", "temperature", "top_p", "max_output_tokens",
        "seed", "stop_sequences",
    }
    _PERMANENT_HTTP_CODES = {400, 401, 403, 404, 405, 413, 415, 422}

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        timeout_seconds: float = 60.0,
        *,
        client: Any | None = None,
        config_factory: Callable[..., Any] | None = None,
        client_factory: Callable[[float], Any] | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty Gemini model identifier")
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._model = model.strip()
        self._api_key = api_key
        self.timeout_seconds = float(timeout_seconds)
        self._client = client
        self._config_factory = config_factory
        self._client_factory = client_factory
        self._genai_module = None
        self._types_module = None
        self._owns_clients = client is None
        if self._client is None and self._client_factory is None:
            try:
                from google import genai
                from google.genai import types
            except ImportError as exc:
                raise ImportError(
                    "GeminiAdapter requires the optional dependency; install with `pip install 'framelang-ai[gemini]'`."
                ) from exc
            self._genai_module = genai
            self._types_module = types
            self._config_factory = types.GenerateContentConfig
        elif self._config_factory is None:
            try:
                from google.genai import types
                self._config_factory = types.GenerateContentConfig
            except ImportError:
                # Injection-friendly fallback for fake clients in CPU-only tests.
                self._config_factory = dict

    @property
    def model_name(self) -> str:
        return self._model

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        conflicts = self._CONFIG_FIELDS.intersection(request.native_options)
        if conflicts:
            raise NonRetryableAdapterError(
                "native_options cannot override FrameLang request fields: "
                + ", ".join(sorted(conflicts))
            )
        config: dict[str, Any] = {
            "system_instruction": request.system_prompt,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_output_tokens": request.max_output_tokens,
        }
        if request.seed is not None:
            config["seed"] = request.seed
        if request.stop:
            config["stop_sequences"] = list(request.stop)
        config.update(dict(request.native_options))

        started = time.perf_counter()
        request_client = self._client
        close_request_client = False
        try:
            if self._client_factory is not None:
                request_client = self._client_factory(request.timeout_seconds)
                close_request_client = request_client is not self._client
            elif self._owns_clients:
                # google-genai configures transport timeout on the Client's
                # HttpOptions, not on GenerateContentConfig. Build a client
                # with this request's remaining wall-time budget so a previous
                # call's timeout cannot silently govern this request.
                http_options = self._types_module.HttpOptions(
                    timeout=max(1, int(request.timeout_seconds * 1000))
                )
                request_client = self._genai_module.Client(
                    api_key=self._api_key,
                    http_options=http_options,
                )
                close_request_client = True
            sdk_config = self._config_factory(**config)
            response = request_client.models.generate_content(
                model=self._model,
                contents=request.user_prompt,
                config=sdk_config,
            )
        except AdapterError:
            raise
        except Exception as exc:
            message = f"Gemini request failed: {type(exc).__name__}: {exc}"
            if self._api_key:
                message = message.replace(self._api_key, "[REDACTED]")
            status = _status_code(exc)
            if status in self._PERMANENT_HTTP_CODES:
                raise NonRetryableAdapterError(message) from exc
            raise AdapterError(message) from exc
        finally:
            if close_request_client:
                close = getattr(request_client, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        # Closing a per-call transport must not hide the
                        # generation result or its original exception.
                        pass

        prompt_feedback = getattr(response, "prompt_feedback", None)
        block_reason = _enum_string(getattr(prompt_feedback, "block_reason", None))
        if block_reason and block_reason.upper() not in {
            "BLOCK_REASON_UNSPECIFIED", "UNSPECIFIED", "0", "NONE"
        }:
            raise NonRetryableAdapterError(
                f"Gemini blocked the prompt by safety policy ({block_reason}); revise the request rather than retrying unchanged"
            )

        candidates = getattr(response, "candidates", None) or []
        if candidates:
            candidate_reason = _enum_string(getattr(candidates[0], "finish_reason", None))
            if candidate_reason and candidate_reason.upper() in {"SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"}:
                raise NonRetryableAdapterError(
                    f"Gemini blocked the candidate by safety policy ({candidate_reason}); revise the request rather than retrying unchanged"
                )
        text = _visible_candidate_text(candidates[0]) if candidates else None
        if text is None:
            text = getattr(response, "text", None)
        if text is None:
            text = ""
        if not isinstance(text, str):
            raise AdapterError("Gemini response text was not a string")
        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = _safe_int(getattr(usage, "prompt_token_count", None))
        candidate_tokens = _safe_int(getattr(usage, "candidates_token_count", None))
        thought_tokens = _safe_int(getattr(usage, "thoughts_token_count", None))
        # FrameLang's output budget accounts for all generated tokens, including
        # provider-reported thinking tokens; retain the split in metadata.
        charged_output_tokens = None if candidate_tokens is None and thought_tokens is None else (candidate_tokens or 0) + (thought_tokens or 0)
        finish_reason = None
        if candidates:
            finish_reason = _enum_string(getattr(candidates[0], "finish_reason", None))
        metadata = {
            "candidate_output_tokens": candidate_tokens,
            "total_token_count": _safe_int(getattr(usage, "total_token_count", None)),
            "thoughts_token_count": thought_tokens,
            "cached_content_token_count": _safe_int(getattr(usage, "cached_content_token_count", None)),
            "response_id": getattr(response, "response_id", None),
        }
        return GenerationResponse(
            text=text,
            model=str(getattr(response, "model_version", None) or self._model),
            input_tokens=prompt_tokens,
            output_tokens=charged_output_tokens,
            latency_seconds=time.perf_counter() - started,
            finish_reason=finish_reason,
            metadata={key: value for key, value in metadata.items() if value is not None},
        )


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _enum_string(value: Any) -> str | None:
    if value is None:
        return None
    enum_value = getattr(value, "value", None)
    if isinstance(enum_value, str):
        return enum_value
    enum_name = getattr(value, "name", None)
    if isinstance(enum_name, str):
        return enum_name
    return str(value)


def _status_code(exc: Exception) -> int | None:
    for value in (
        getattr(exc, "code", None),
        getattr(exc, "status_code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
    ):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _visible_candidate_text(candidate: Any) -> str | None:
    """Collect only non-thought text parts when the SDK exposes part metadata."""
    content = getattr(candidate, "content", None)
    parts = getattr(content, "parts", None)
    if not parts:
        return None
    visible: list[str] = []
    saw_text = False
    for part in parts:
        if getattr(part, "thought", False) is True:
            continue
        part_text = getattr(part, "text", None)
        if isinstance(part_text, str):
            saw_text = True
            visible.append(part_text)
    return "".join(visible) if saw_text else None
