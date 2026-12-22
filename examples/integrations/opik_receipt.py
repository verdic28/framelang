"""Attach a FrameLang receipt reference to the active Opik trace.

Install: pip install opik
Call this from inside an Opik @track function or active trace context.
The full receipt should be retained as a CI/audit artifact; only identifiers,
verdicts and hashes are copied into Opik metadata.
"""
from __future__ import annotations

from framelang.receipt import ValidationReceipt


def attach_receipt_to_current_opik_trace(receipt: ValidationReceipt) -> None:
    try:
        from opik import opik_context
    except ImportError as exc:  # pragma: no cover - optional integration
        raise RuntimeError("Install the optional integration with `pip install opik`.") from exc

    payload = receipt.payload
    opik_context.update_current_trace(
        metadata={
            "framelang.receipt_id": payload["receipt_id"],
            "framelang.receipt_sha256": receipt.digest,
            "framelang.receipt_schema_version": payload["receipt_schema_version"],
            "framelang.gate_decision": payload["policy"]["gate_decision"],
            "framelang.runtime_verdict": payload["execution"]["runtime_verdict"],
            "framelang.risk_tier": payload["policy"]["risk_tier"],
            "framelang.release_gate_ready": payload["completeness"]["release_gate_ready"],
        },
        tags=["framelang", "ai-validation"],
    )
