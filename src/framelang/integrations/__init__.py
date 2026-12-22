"""Optional integrations for attaching FrameLang evidence to observability tools.

Importing this package has no third-party SDK side effects. Integration SDKs are
imported lazily only when the corresponding attach helper is called without an
injected client/context object.
"""

from .receipts import (
    attach_receipt_to_langfuse_current_span,
    attach_receipt_to_opik_context,
    receipt_trace_metadata,
)

__all__ = [
    "receipt_trace_metadata",
    "attach_receipt_to_opik_context",
    "attach_receipt_to_langfuse_current_span",
]
