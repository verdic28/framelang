from __future__ import annotations

from types import SimpleNamespace

import pytest

from framelang.models import OutputSpec, TaskSpec
from framelang.validators import ValidatorRegistry
from framelang.integrations._frameworks import (
    FrameLangContractViolation,
    candidate_to_text,
    format_validation_issues,
    report_metadata,
    validate_candidate,
)
from framelang.integrations.langgraph import contract_node, validation_router


def _task() -> TaskSpec:
    return TaskSpec(
        name="invoice",
        prompt="Validate an invoice object.",
        output=OutputSpec(
            format="json",
            schema={
                "type": "object",
                "required": ["invoice_id", "total"],
                "properties": {
                    "invoice_id": {"type": "string"},
                    "total": {"type": "number", "minimum": 0},
                },
                "additionalProperties": False,
            },
        ),
    )


def test_candidate_to_text_serializes_mapping_as_compact_json():
    assert candidate_to_text({"b": 2, "a": 1}) == '{"b":2,"a":1}'


def test_candidate_to_text_rejects_non_finite_numbers():
    with pytest.raises(TypeError, match="cannot serialize"):
        candidate_to_text({"total": float("nan")})


def test_validate_candidate_accepts_valid_contract():
    report = validate_candidate('{"invoice_id":"INV-1","total":42}', _task())
    assert report.ok is True
    assert report.issues == ()


def test_validate_candidate_rejects_contract_violation():
    report = validate_candidate('{"invoice_id":"INV-1","total":-1}', _task())
    assert report.ok is False
    assert any(issue.code == "schema_minimum" for issue in report.issues)


def test_report_metadata_does_not_include_raw_candidate():
    task = _task()
    report = validate_candidate('{"invoice_id":"SECRET","total":-1}', task)
    metadata = report_metadata(report, task, "unit-test")
    assert metadata["framelang"]["passed"] is False
    assert "schema_minimum" in metadata["framelang"]["issue_codes"]
    assert "SECRET" not in str(metadata)


def test_format_validation_issues_is_bounded_and_does_not_include_candidate():
    report = validate_candidate('{"invoice_id":"SECRET","total":-1}', _task())
    message = format_validation_issues(report, max_chars=80)
    assert len(message) <= 80
    assert "SECRET" not in message


def test_contract_violation_exception_preserves_report():
    report = validate_candidate('{"invoice_id":"INV-1","total":-1}', _task())
    error = FrameLangContractViolation(report)
    assert error.report is report
    assert "schema_minimum" in str(error)


def test_langgraph_contract_node_passes_and_serializes_report():
    node = contract_node(_task(), output_key="candidate")
    update = node({"candidate": '{"invoice_id":"INV-1","total":42}'})
    assert update["framelang_passed"] is True
    assert update["framelang_validation"]["contract_version"] == "1"
    assert update["framelang_validation"]["issues"] == []


def test_langgraph_contract_node_rejects_invalid_output():
    node = contract_node(_task(), output_key="candidate")
    update = node({"candidate": '{"invoice_id":"INV-1","total":-1}'})
    assert update["framelang_passed"] is False
    assert "schema_minimum" in update["framelang_issue_codes"]


def test_langgraph_contract_node_reports_missing_output():
    node = contract_node(_task(), output_key="candidate")
    update = node({})
    assert update["framelang_passed"] is False
    assert update["framelang_issue_codes"] == ["missing_output"]


@pytest.mark.parametrize(
    ("report_ok", "attempts", "expected"),
    [
        (True, 1, "accepted"),
        (False, 1, "repair"),
        (False, 2, "repair"),
        (False, 3, "rejected"),
    ],
)
def test_langgraph_router_routes_by_verdict_and_persisted_budget(report_ok, attempts, expected):
    state = {
        "framelang_validation": {"ok": report_ok},
        "framelang_attempts": attempts,
    }
    assert validation_router(state, max_attempts=3) == expected


def test_langgraph_router_rejects_missing_or_malformed_report():
    with pytest.raises(ValueError, match="serialized FrameLang report"):
        validation_router({})
    with pytest.raises(ValueError, match="positive integer"):
        validation_router(
            {"framelang_validation": {"ok": False}, "framelang_attempts": True}
        )


def test_langgraph_router_does_not_mutate_state():
    state = {
        "framelang_validation": {"ok": False},
        "framelang_attempts": 1,
    }
    original = dict(state)
    validation_router(state)
    assert state == original


def test_registry_argument_must_be_a_framelang_registry():
    with pytest.raises(TypeError, match="ValidatorRegistry"):
        validate_candidate("{}", _task(), validators=object())  # type: ignore[arg-type]
