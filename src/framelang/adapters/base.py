"""Stable interface implemented by every model/provider integration."""
from __future__ import annotations
from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Protocol, runtime_checkable

@dataclass(frozen=True)
class GenerationRequest:
    system_prompt: str
    user_prompt: str
    max_output_tokens: int = 1200
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None
    stop: tuple[str, ...] = ()
    timeout_seconds: float = 60.0
    native_options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.system_prompt, str) or not isinstance(self.user_prompt, str):
            raise TypeError("generation prompts must be strings")
        if isinstance(self.max_output_tokens, bool) or not isinstance(self.max_output_tokens, int) or self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be a positive integer")
        if isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float)) or not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be a finite number in [0, 2]")
        if isinstance(self.top_p, bool) or not isinstance(self.top_p, (int, float)) or not math.isfinite(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be a finite number in (0, 1]")
        if self.seed is not None and (isinstance(self.seed, bool) or not isinstance(self.seed, int)):
            raise ValueError("seed must be an integer or null")
        if not isinstance(self.stop, tuple) or any(not isinstance(x, str) or not x for x in self.stop):
            raise ValueError("stop must be a tuple of non-empty strings")
        if isinstance(self.timeout_seconds, bool) or not isinstance(self.timeout_seconds, (int, float)) or not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a finite positive number")
        if not isinstance(self.native_options, Mapping):
            raise TypeError("native_options must be a mapping")

@dataclass(frozen=True)
class GenerationResponse:
    text: str
    model: str = "unknown"
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_seconds: float | None = None
    finish_reason: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("response text must be a string")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("response model must be a non-empty string")
        for name in ("input_tokens", "output_tokens"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                raise ValueError(f"{name} must be a non-negative integer or null")
        if self.latency_seconds is not None and (isinstance(self.latency_seconds, bool) or not isinstance(self.latency_seconds, (int, float)) or not math.isfinite(self.latency_seconds) or self.latency_seconds < 0):
            raise ValueError("latency_seconds must be a finite non-negative number or null")
        if self.finish_reason is not None and not isinstance(self.finish_reason, str):
            raise TypeError("finish_reason must be a string or null")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")

@runtime_checkable
class ModelAdapter(Protocol):
    """Synchronous chat-completion contract.

    An adapter must return text and should report provider token usage when known.
    It must not log credentials or silently mutate request constraints.
    """
    @property
    def model_name(self) -> str: ...
    def generate(self, request: GenerationRequest) -> GenerationResponse: ...
