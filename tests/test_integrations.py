from __future__ import annotations

from types import SimpleNamespace

import pytest

from framelang.integrations import (
    attach_receipt_to_langfuse_current_span,
    attach_receipt_to_opik_context,
    receipt_trace_metadata,
)
from framelang.receipt import PolicyBundle, ReceiptContext, ValidationReceipt


def _sha(char: str) -> str:
    return char * 64


def _receipt() -> ValidationReceipt:
    run_result = SimpleNamespace(
        to_dict=lambda: {
            "task_name": "invoice-json",
            "passed": True,
            "output": '{"invoice_id":"INV-7","total":42}',
            "attempts": [
                {
                    "number": 1,
                    "passed": True,
                    "output": '{"invoice_id":"INV-7","total":42}',
                    "issues": [],
                    "model": "test-model-v1",
                    "output_tokens": 8,
                    "token_count_is_estimate": False,
                    "latency_seconds": 0.12,
                    "finish_reason": "stop",
                    "adapter_error": None,
                }
            ],
            "total_output_tokens": 8,
            "token_count_is_estimate": False,
            "elapsed_seconds": 0.12,
            "stop_reason": "validated",
            "validation": {"ok": True, "issues": [], "details": {}},
            "metadata": {"contract_version": "1.0"},
        }
    )
    context = ReceiptContext(
        system_id="invoice-agent",
        commit_sha="a" * 40,
        prompt_template_sha256=_sha("b"),
        risk_tier="MEDIUM",
        policy_bundle=PolicyBundle("invoice-policy", "1", _sha("c")),
    )
    return ValidationReceipt.from_run_result(run_result, context)


class FakeOpikContext:
    def __init__(self):
        self.trace_calls = []
        self.span_calls = []

    def update_current_trace(self, **kwargs):
        self.trace_calls.append(kwargs)

    def update_current_span(self, **kwargs):
        self.span_calls.append(kwargs)


class FakeLangfuseClient:
    def __init__(self):
        self.span_calls = []

    def update_current_span(self, **kwargs):
        self.span_calls.append(kwargs)


def test_receipt_metadata_is_small_and_does_not_include_raw_prompt_or_output():
    receipt = _receipt()
    metadata = receipt_trace_metadata(receipt)

    assert metadata["framelang.receipt_id"] == receipt.payload["receipt_id"]
    assert metadata["framelang.receipt_sha256"] == receipt.digest
    assert metadata["framelang.runtime_verdict"] == "PASS"
    assert metadata["framelang.gate_decision"] == "PASS"
    assert all(isinstance(value, (str, bool, int, float)) for value in metadata.values())
    assert "output" not in metadata
    assert "prompt" not in metadata
    assert '{"invoice_id":"INV-7","total":42}' not in str(metadata)


def test_opik_helper_attaches_to_trace_and_span_without_raw_content():
    receipt = _receipt()
    context = FakeOpikContext()

    returned = attach_receipt_to_opik_context(receipt, opik_context=context)

    assert context.trace_calls[0]["metadata"] == returned
    assert context.trace_calls[0]["tags"] == ["framelang", "ai-validation"]
    assert context.span_calls[0]["metadata"] == returned
    assert "output" not in returned


def test_opik_helper_can_target_only_span():
    context = FakeOpikContext()
    attach_receipt_to_opik_context(_receipt(), opik_context=context, update_trace=False, update_span=True)
    assert context.trace_calls == []
    assert len(context.span_calls) == 1


def test_opik_helper_requires_trace_or_span_target():
    with pytest.raises(ValueError, match="at least one"):
        attach_receipt_to_opik_context(
            _receipt(), opik_context=FakeOpikContext(), update_trace=False, update_span=False
        )


def test_langfuse_helper_attaches_compact_metadata_to_current_span():
    receipt = _receipt()
    client = FakeLangfuseClient()

    returned = attach_receipt_to_langfuse_current_span(receipt, langfuse_client=client)

    assert client.span_calls == [{"metadata": returned}]
    assert returned["framelang.receipt_sha256"] == receipt.digest
    assert "output" not in returned


def test_integration_helpers_reject_modified_receipt():
    receipt = _receipt()
    receipt.payload["system"]["system_id"] = "tampered"

    with pytest.raises(ValueError, match="invalid FrameLang receipt"):
        receipt_trace_metadata(receipt)


def test_langfuse_and_opik_helpers_do_not_mutate_receipt():
    receipt = _receipt()
    original = receipt.to_dict()

    attach_receipt_to_opik_context(receipt, opik_context=FakeOpikContext())
    attach_receipt_to_langfuse_current_span(receipt, langfuse_client=FakeLangfuseClient())

    assert receipt.to_dict() == original
