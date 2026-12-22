"""Attach compact, privacy-conscious FrameLang receipt references to traces.

The full receipt should remain in an artifact store or CI evidence bundle.
Only a small allow-list of identifiers, verdicts and hashes is copied into an
observability platform. Raw prompts, model outputs, secrets and waiver reasons
are deliberately excluded.
"""
from __future__ import annotations

from typing import Any

from ..receipt import ValidationReceipt


def receipt_trace_metadata(receipt: ValidationReceipt) -> dict[str, Any]:
    """Return an allow-listed metadata projection of a verified receipt.

    The receipt's own SHA-256 digest is checked before publishing the reference.
    This checks internal consistency; it does not establish a trusted signer or
    independently anchor the receipt against replacement.
    """
    if not isinstance(receipt, ValidationReceipt):
        raise TypeError("receipt must be a framelang.ValidationReceipt")

    verification = receipt.verify()
    if not verification.valid:
        raise ValueError(f"cannot publish an invalid FrameLang receipt: {verification.message}")

    payload = receipt.payload
    system = payload.get("system") or {}
    execution = payload.get("execution") or {}
    policy = payload.get("policy") or {}
    completeness = payload.get("completeness") or {}

    # Keep values scalar and small: tracing backends often impose metadata limits.
    metadata: dict[str, Any] = {
        "framelang.receipt_id": payload.get("receipt_id"),
        "framelang.receipt_sha256": receipt.digest,
        "framelang.receipt_schema_version": payload.get("receipt_schema_version"),
        "framelang.system_id": system.get("system_id"),
        "framelang.task_name": execution.get("task_name"),
        "framelang.runtime_verdict": execution.get("runtime_verdict"),
        "framelang.gate_decision": policy.get("gate_decision"),
        "framelang.risk_tier": policy.get("risk_tier"),
        "framelang.release_gate_ready": completeness.get("release_gate_ready"),
    }
    return {key: value for key, value in metadata.items() if value is not None}


def attach_receipt_to_opik_context(
    receipt: ValidationReceipt,
    *,
    opik_context: Any | None = None,
    update_trace: bool = True,
    update_span: bool = True,
) -> dict[str, Any]:
    """Attach receipt references to the active Opik trace and/or span.

    Call inside an active ``@opik.track`` function or Opik trace context. The
    Opik SDK is optional. ``opik_context`` can be injected for tests or custom
    integrations.
    """
    if not update_trace and not update_span:
        raise ValueError("at least one of update_trace or update_span must be true")
    if opik_context is None:
        try:
            from opik import opik_context as context  # pragma: no cover - optional SDK
        except ImportError as exc:  # pragma: no cover - optional SDK
            raise RuntimeError("Install the Opik integration with `pip install opik`.") from exc
        opik_context = context

    metadata = receipt_trace_metadata(receipt)
    if update_trace:
        opik_context.update_current_trace(
            metadata=metadata,
            tags=["framelang", "ai-validation"],
        )
    if update_span:
        opik_context.update_current_span(metadata=metadata)
    return metadata


def attach_receipt_to_langfuse_current_span(
    receipt: ValidationReceipt,
    *,
    langfuse_client: Any | None = None,
) -> dict[str, Any]:
    """Attach receipt references to the active Langfuse v5 observation span.

    Call inside ``@observe`` or ``get_client().start_as_current_observation``.
    The full receipt is intentionally not sent to Langfuse metadata.
    """
    if langfuse_client is None:
        try:
            from langfuse import get_client  # pragma: no cover - optional SDK
        except ImportError as exc:  # pragma: no cover - optional SDK
            raise RuntimeError("Install the Langfuse integration with `pip install 'langfuse>=5,<6'`.") from exc
        langfuse_client = get_client()

    metadata = receipt_trace_metadata(receipt)
    langfuse_client.update_current_span(metadata=metadata)
    return metadata
