"""Public immutable data contracts shared by the DSL, adapters and runtime."""
from __future__ import annotations
from dataclasses import dataclass, field
import math
from typing import Any, Mapping

@dataclass(frozen=True)
class BudgetSpec:
    max_attempts: int = 3
    max_output_tokens: int = 1200
    max_total_output_tokens: int = 3600
    max_wall_seconds: float = 120.0
    max_feedback_chars: int = 1200

    def __post_init__(self) -> None:
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int) or not 1 <= self.max_attempts <= 8:
            raise ValueError("budget.max_attempts must be between 1 and 8")
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in (self.max_output_tokens, self.max_total_output_tokens)):
            raise ValueError("token budgets must be positive")
        if isinstance(self.max_wall_seconds, bool) or not isinstance(self.max_wall_seconds, (int, float)) or not math.isfinite(self.max_wall_seconds) or self.max_wall_seconds <= 0:
            raise ValueError("budget.max_wall_seconds must be a finite positive number")
        if isinstance(self.max_feedback_chars, bool) or not isinstance(self.max_feedback_chars, int) or self.max_feedback_chars < 0:
            raise ValueError("budget.max_feedback_chars must be a non-negative integer")

@dataclass(frozen=True)
class GenerationSpec:
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = 20261221
    stop: tuple[str, ...] = ()
    native_options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float)) or not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2:
            raise ValueError("generation.temperature must be a finite number in [0, 2]")
        if isinstance(self.top_p, bool) or not isinstance(self.top_p, (int, float)) or not math.isfinite(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError("generation.top_p must be a finite number in (0, 1]")
        if self.seed is not None and (isinstance(self.seed, bool) or not isinstance(self.seed, int)):
            raise ValueError("generation.seed must be an integer or null")
        if not isinstance(self.stop, tuple) or any(not isinstance(x, str) or not x for x in self.stop):
            raise ValueError("generation.stop must be a tuple of non-empty strings")
        if not isinstance(self.native_options, Mapping):
            raise TypeError("generation.native_options must be an object/mapping")

@dataclass(frozen=True)
class OutputSpec:
    format: str = "text"
    schema: Mapping[str, Any] | None = None
    validators: tuple[str, ...] = ()
    begin_marker: str | None = None
    end_marker: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.format, str) or self.format not in {"text", "json", "python", "sql", "cpp"}:
            raise ValueError("output.format must be one of: text, json, python, sql, cpp")
        if self.schema is not None and not isinstance(self.schema, Mapping):
            raise TypeError("output.schema must be an object/mapping")
        if not isinstance(self.validators, tuple) or any(not isinstance(x, str) or not x for x in self.validators):
            raise ValueError("output.validators must be a tuple of non-empty strings")
        if (self.begin_marker is None) != (self.end_marker is None):
            raise ValueError("output.begin_marker and output.end_marker must be set together")
        if self.begin_marker is not None and (not isinstance(self.begin_marker, str) or not isinstance(self.end_marker, str) or not self.begin_marker or not self.end_marker):
            raise ValueError("output markers must be non-empty strings")
        if self.begin_marker == self.end_marker and self.begin_marker is not None:
            raise ValueError("output markers must be different")

@dataclass(frozen=True)
class RetrySpec:
    include_previous_output: bool = True
    include_failure_feedback: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.include_previous_output, bool) or not isinstance(self.include_failure_feedback, bool):
            raise ValueError("retry flags must be booleans")

@dataclass(frozen=True)
class TaskSpec:
    name: str
    prompt: str
    objective: str = "Produce the requested output and satisfy every declared invariant."
    system: str = ""
    driver: str = "general"
    invariants: tuple[str, ...] = ()
    output: OutputSpec = field(default_factory=OutputSpec)
    budget: BudgetSpec = field(default_factory=BudgetSpec)
    generation: GenerationSpec = field(default_factory=GenerationSpec)
    retry: RetrySpec = field(default_factory=RetrySpec)
    version: str = "1"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in ("name", "prompt", "objective", "system", "driver", "version"):
            if not isinstance(getattr(self, field_name), str):
                raise TypeError(f"{field_name} must be a string")
        if not self.name.strip():
            raise ValueError("task name cannot be empty")
        if not self.prompt.strip():
            raise ValueError("task request/prompt cannot be empty")
        if not self.driver.strip():
            raise ValueError("task driver cannot be empty")
        if not isinstance(self.output, OutputSpec) or not isinstance(self.budget, BudgetSpec) or not isinstance(self.generation, GenerationSpec) or not isinstance(self.retry, RetrySpec):
            raise TypeError("output, budget, generation and retry must use their corresponding FrameLang spec types")
        if not isinstance(self.invariants, tuple) or any(not isinstance(x, str) or not x for x in self.invariants):
            raise ValueError("invariants must be a tuple of non-empty strings")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be an object/mapping")
