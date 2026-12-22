"""Attach a verified FrameLang receipt reference to an active Opik trace/span.

Install: pip install opik framelang-ai
Call from inside an Opik @track function or active trace context. The complete
receipt should be retained as a CI/audit artifact; only a compact metadata
projection is copied into Opik.
"""
from __future__ import annotations

from framelang import ValidationReceipt
from framelang.integrations import attach_receipt_to_opik_context


def attach_receipt_to_current_opik_trace(receipt: ValidationReceipt) -> None:
    attach_receipt_to_opik_context(receipt)


if __name__ == "__main__":
    import opik

    receipt = ValidationReceipt.read("artifacts/validation-receipt.json")

    @opik.track(name="review-invoice")
    def traced_validation() -> dict[str, str]:
        attach_receipt_to_current_opik_trace(receipt)
        return {"status": "receipt-linked"}

    traced_validation()
