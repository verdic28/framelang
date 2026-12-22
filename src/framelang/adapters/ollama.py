"""Native Ollama ``/api/chat`` adapter; no Ollama Python package required."""
from __future__ import annotations
import json
import time
import urllib.error
import urllib.request
from .base import GenerationRequest, GenerationResponse
from ..errors import AdapterError, NonRetryableAdapterError

class OllamaAdapter:
    def __init__(self, host: str = "http://localhost:11434", model: str = "qwen3:1.7b", timeout_seconds: float = 120.0):
        if not host.startswith(("http://", "https://")):
            raise ValueError("host must be an explicit http:// or https:// URL")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty model identifier")
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.host = host.rstrip("/")
        self._model = model
        self.timeout_seconds = float(timeout_seconds)

    @property
    def model_name(self) -> str:
        return self._model

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        options = {"num_predict": request.max_output_tokens, "temperature": request.temperature, "top_p": request.top_p}
        if request.seed is not None:
            options["seed"] = request.seed
        reserved = {"num_predict", "temperature", "top_p", "seed", "stop"}
        conflicts = reserved.intersection(request.native_options)
        if conflicts:
            raise NonRetryableAdapterError(
                f"native_options cannot override budget/sampling fields: {', '.join(sorted(conflicts))}"
            )
        options.update(dict(request.native_options))
        body = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "stream": False,
            "options": options,
        }
        if request.stop:
            options["stop"] = list(request.stop)
        req = urllib.request.Request(
            f"{self.host}/api/chat", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=min(request.timeout_seconds, self.timeout_seconds)) as response:
                raw = response.read(8 * 1024 * 1024 + 1)
                if len(raw) > 8 * 1024 * 1024:
                    raise AdapterError("Ollama response exceeded 8 MiB safety limit")
                payload = json.loads(raw.decode("utf-8"))
            message = payload.get("message") or {}
            text = message.get("content")
            if not isinstance(text, str):
                raise ValueError("Ollama response has no text message.content")
            return GenerationResponse(
                text=text, model=str(payload.get("model", self._model)),
                input_tokens=_safe_int(payload.get("prompt_eval_count")),
                output_tokens=_safe_int(payload.get("eval_count")),
                latency_seconds=time.perf_counter() - started,
                finish_reason=(
                    str(payload.get("done_reason"))
                    if payload.get("done_reason") is not None
                    else ("stop" if payload.get("done") else None)
                ),
                metadata={"total_duration_ns": payload.get("total_duration")},
            )
        except AdapterError:
            raise
        except urllib.error.HTTPError as exc:
            detail = exc.read(2048).decode("utf-8", "replace")
            message = f"Ollama HTTP {exc.code}: {detail[:500]}"
            if exc.code in {400, 401, 403, 404, 405, 413, 415, 422}:
                raise NonRetryableAdapterError(message) from exc
            raise AdapterError(message) from exc
        except urllib.error.URLError as exc:
            raise AdapterError(f"could not reach Ollama at {self.host}: {exc.reason}") from exc
        except (ValueError, TypeError) as exc:
            raise AdapterError(f"invalid Ollama response: {exc}") from exc

def _safe_int(v):
    if isinstance(v, bool):
        return None
    try:
        parsed = int(v) if v is not None else None
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if parsed is not None and parsed >= 0 else None
