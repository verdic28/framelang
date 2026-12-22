"""Attach a FrameLang Validation Receipt reference to an active Langfuse v5 span.

Install: pip install 'langfuse>=5,<6' framelang-ai
Call from inside an @observe function or start_as_current_observation context.
The complete receipt should be retained as a CI/audit artifact; only a compact,
verified metadata projection is sent to Langfuse.
"""
from __future__ import annotations

from framelang import ValidationReceipt
from framelang.integrations import attach_receipt_to_langfuse_current_span


def attach_receipt_to_current_langfuse_span(receipt: ValidationReceipt) -> None:
    attach_receipt_to_langfuse_current_span(receipt)


if __name__ == "__main__":
    from langfuse import get_client

    # Replace this with a receipt loaded from your CI or application artifact store.
    receipt = ValidationReceipt.read("artifacts/validation-receipt.json")
    langfuse = get_client()

    with langfuse.start_as_current_observation(as_type="span", name="framelang-validation"):
        attach_receipt_to_current_langfuse_span(receipt)

    langfuse.flush()
