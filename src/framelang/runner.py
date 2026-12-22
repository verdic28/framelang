"""Deterministic FrameLang execution, validation and bounded repair loop."""
from __future__ import annotations
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping
from .adapters.base import GenerationRequest, GenerationResponse, ModelAdapter
from .errors import AdapterError, NonRetryableAdapterError, ValidationConfigurationError
from .ledger import AuditLedger
from .models import TaskSpec
from .prompts import build_system_prompt, build_user_prompt, extract_output
from .validators import ValidationIssue, ValidationReport, ValidatorRegistry

@dataclass(frozen=True)
class AttemptResult:
    number: int
    passed: bool
    output: str
    issues: tuple[ValidationIssue, ...]
    model: str
    output_tokens: int
    token_count_is_estimate: bool
    latency_seconds: float | None
    finish_reason: str | None
    adapter_error: str | None = None

@dataclass(frozen=True)
class RunResult:
    task_name: str
    passed: bool
    output: str
    model: str
    attempts: tuple[AttemptResult, ...]
    total_output_tokens: int
    token_count_is_estimate: bool
    elapsed_seconds: float
    stop_reason: str
    validation: ValidationReport
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name, "passed": self.passed, "output": self.output,
            "model": self.model, "attempts": [
                {**asdict(a), "issues": [asdict(i) for i in a.issues]} for a in self.attempts
            ],
            "total_output_tokens": self.total_output_tokens,
            "token_count_is_estimate": self.token_count_is_estimate,
            "elapsed_seconds": self.elapsed_seconds, "stop_reason": self.stop_reason,
            "validation": {"ok": self.validation.ok, "issues": [asdict(i) for i in self.validation.issues], "details": dict(self.validation.details)},
            "metadata": dict(self.metadata),
        }

class FrameLangEngine:
    """Execute one declarative contract against any ``ModelAdapter``.

    Control flow, retry policy, extraction, validation and audit event structure
    are deterministic. The model's generated text is not deterministic unless the
    selected model/provider actually supports reproducible decoding and honours it.
    """
    def __init__(self, adapter: ModelAdapter, validators: ValidatorRegistry | None = None,
                 ledger: AuditLedger | None = None, request_timeout_seconds: float = 60.0):
        if not callable(getattr(adapter, "generate", None)):
            raise TypeError("adapter must implement generate(GenerationRequest)")
        if not isinstance(request_timeout_seconds, (int, float)) or isinstance(request_timeout_seconds, bool) or not math.isfinite(request_timeout_seconds) or request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be a finite positive number")
        self.adapter = adapter
        self.validators = validators or ValidatorRegistry()
        self.ledger = ledger
        self.request_timeout_seconds = request_timeout_seconds

    def run(self, task: TaskSpec, user_input: str | None = None) -> RunResult:
        if not isinstance(user_input, (str, type(None))):
            raise TypeError("user_input must be a string or None")
        prompt_material = task.prompt + task.system + task.objective + (user_input or "")
        if len(prompt_material.encode("utf-8")) > 8 * 1024 * 1024:
            raise ValueError("combined task and user input exceeds the 8 MiB prompt limit")
        started = time.perf_counter()
        attempts: list[AttemptResult] = []
        total_tokens = 0
        any_estimated = False
        last_output = ""
        last_report = ValidationReport(False, (ValidationIssue("not_run", "no generation attempt completed"),))
        stop_reason = "max_attempts_reached"
        for number in range(1, task.budget.max_attempts + 1):
            elapsed = time.perf_counter() - started
            if elapsed >= task.budget.max_wall_seconds:
                stop_reason = "wall_time_budget_exhausted"
                break
            if total_tokens >= task.budget.max_total_output_tokens:
                stop_reason = "total_output_token_budget_exhausted"
                break
            failure_feedback = _format_issues(last_report.issues, task.budget.max_feedback_chars) if number > 1 and task.retry.include_failure_feedback else ""
            previous = last_output[:task.budget.max_feedback_chars] if number > 1 and task.retry.include_previous_output else ""
            remaining_wall = task.budget.max_wall_seconds - elapsed
            remaining_tokens = task.budget.max_total_output_tokens - total_tokens
            request = GenerationRequest(
                system_prompt=build_system_prompt(task, number, failure_feedback),
                user_prompt=build_user_prompt(task, user_input, number, previous),
                max_output_tokens=min(task.budget.max_output_tokens, remaining_tokens),
                temperature=task.generation.temperature,
                top_p=task.generation.top_p,
                seed=None if task.generation.seed is None else task.generation.seed + (number - 1) * 17,
                stop=task.generation.stop,
                timeout_seconds=min(self.request_timeout_seconds, remaining_wall),
                native_options=task.generation.native_options,
            )
            response: GenerationResponse | None = None
            adapter_error: str | None = None
            fatal_adapter_error = False
            try:
                raw_response = self.adapter.generate(request)
                if not isinstance(raw_response, GenerationResponse):
                    raise AdapterError("adapter.generate must return GenerationResponse")
                response = raw_response
                if not isinstance(response.text, str):
                    raise AdapterError("adapter response text must be a string")
                if len(response.text.encode("utf-8")) > 4 * 1024 * 1024:
                    raise AdapterError("provider output exceeded the 4 MiB runtime safety limit")
                extraction = extract_output(response.text, task)
                used_tokens, estimate = _resolve_output_tokens(response)
                total_tokens += used_tokens
                any_estimated = any_estimated or estimate
                if not extraction.ok:
                    last_output = ""
                    last_report = ValidationReport(False, (ValidationIssue("output_extraction", extraction.issue or "could not extract output"),))
                else:
                    last_output = extraction.text
                    last_report = self.validators.validate(last_output, task)
                if _is_truncation_finish_reason(response.finish_reason):
                    last_report = _append_issue(last_report, ValidationIssue("incomplete_generation", f"provider stopped generation because the output limit was reached ({response.finish_reason})"))
                if used_tokens > task.budget.max_output_tokens:
                    last_report = _append_issue(last_report, ValidationIssue("per_call_token_budget_exceeded", f"adapter reported {used_tokens} output tokens, over the requested per-call cap of {task.budget.max_output_tokens}"))
                if total_tokens > task.budget.max_total_output_tokens:
                    last_report = _append_issue(last_report, ValidationIssue("total_token_budget_exceeded", f"reported/estimated total {total_tokens} tokens exceeds total budget {task.budget.max_total_output_tokens}"))
                if time.perf_counter() - started > task.budget.max_wall_seconds:
                    last_report = _append_issue(last_report, ValidationIssue("wall_time_budget_exceeded", "generation returned after the workflow wall-time budget"))
                if last_report.ok:
                    stop_reason = "validated"
            except Exception as exc:
                adapter_error = f"{type(exc).__name__}: {exc}"
                fatal_adapter_error = isinstance(exc, NonRetryableAdapterError)
                last_output = ""
                last_report = ValidationReport(False, (ValidationIssue("adapter_error", adapter_error[:task.budget.max_feedback_chars]),))
                used_tokens = 0
                estimate = True
                any_estimated = any_estimated or estimate
            latency = response.latency_seconds if response else None
            model = response.model if response else self.adapter.model_name
            finish = response.finish_reason if response else None
            attempt = AttemptResult(
                number=number, passed=last_report.ok, output=last_output,
                issues=last_report.issues, model=model, output_tokens=used_tokens,
                token_count_is_estimate=estimate, latency_seconds=latency,
                finish_reason=finish, adapter_error=adapter_error,
            )
            attempts.append(attempt)
            if self.ledger:
                concise = f"issues={','.join(i.code for i in last_report.issues) or 'none'};tokens={used_tokens};model={model}"
                self.ledger.append("generation_attempt", task.name, concise, "PASS" if last_report.ok else "FAIL", number)
            if last_report.ok:
                stop_reason = "validated"
                break
            issue_codes = {issue.code for issue in last_report.issues}
            if fatal_adapter_error:
                stop_reason = "non_retryable_adapter_error"
                break
            if "wall_time_budget_exceeded" in issue_codes:
                stop_reason = "wall_time_budget_exhausted"
                break
            if "total_token_budget_exceeded" in issue_codes:
                stop_reason = "total_output_token_budget_exhausted"
                break
            stop_reason = "max_attempts_reached"
        elapsed = time.perf_counter() - started
        if not attempts and stop_reason == "max_attempts_reached":
            stop_reason = "no_attempt_started"
        if self.ledger:
            self.ledger.append("task_complete", task.name, f"passed={last_report.ok};attempts={len(attempts)};tokens={total_tokens}", "PASS" if last_report.ok else "FAIL")
        return RunResult(
            task_name=task.name, passed=last_report.ok, output=last_output,
            model=attempts[-1].model if attempts else self.adapter.model_name,
            attempts=tuple(attempts), total_output_tokens=total_tokens,
            token_count_is_estimate=any_estimated, elapsed_seconds=elapsed,
            stop_reason=stop_reason, validation=last_report,
            metadata={"driver": task.driver, "contract_version": task.version, "control_flow": "framelang-runtime-v1"},
        )

def _estimate_tokens(text: str) -> int:
    # Conservative coarse heuristic only; exact token counts require tokenizer/provider usage.
    return max(1, math.ceil(len(text.encode("utf-8")) / 4)) if text else 0


def _resolve_output_tokens(response: GenerationResponse) -> tuple[int, bool]:
    """Resolve provider token usage without allowing a zero-count bypass.

    Some providers/adapters report zero even when they return non-empty output.
    Such a count is treated as unavailable and replaced by the conservative
    byte-based estimate. A true zero for an empty response remains exact.
    """
    reported = response.output_tokens
    if reported is not None and reported > 0:
        return reported, False
    if reported == 0 and not response.text:
        return 0, False
    return _estimate_tokens(response.text), True

def _format_issues(issues: tuple[ValidationIssue, ...], limit: int) -> str:
    text = "\n".join(f"- [{i.code}] {i.message}" for i in issues) or "No specific failure details were returned. Re-check the contract."
    return text[:limit]

def _append_issue(report: ValidationReport, issue: ValidationIssue) -> ValidationReport:
    return ValidationReport(False, (*report.issues, issue), report.details)


def _is_truncation_finish_reason(reason: str | None) -> bool:
    if not isinstance(reason, str):
        return False
    normalized = reason.strip().lower().replace("-", "_").replace(" ", "_")
    return normalized in {"max_tokens", "max_output_tokens", "length", "token_limit", "finish_reason_max_tokens"}
