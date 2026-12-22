# Opik integration: link traces and spans to validation receipts

[Opik](https://github.com/comet-ml/opik) provides tracing and evaluation for LLM applications. FrameLang complements it by producing a portable deterministic validation receipt. Keep the complete receipt in your artifact store; attach its identifier and digest to the active Opik trace and span.

Install `opik` and `framelang-ai`. Call [`examples/integrations/opik_receipt.py`](../../examples/integrations/opik_receipt.py) from inside an Opik tracked function. The reusable helper is `framelang.integrations.attach_receipt_to_opik_context`. It uses the documented `opik_context.update_current_trace(metadata=..., tags=...)` and `opik_context.update_current_span(metadata=...)` APIs.

Only a compact, allow-listed metadata projection is sent: receipt ID and SHA-256 digest, schema version, system/task identifiers, runtime verdict, policy-gate decision, risk tier and evidence-completeness flag. Raw prompts, outputs, secrets and waiver reasons remain in the full receipt artifact and are not copied to Opik.

The helper verifies the receipt's internal digest before attaching it. A digest alone is not a digital signature or an independently anchored proof of origin; configure trusted signing and key management separately when required.

See the [Opik Python SDK documentation](https://www.comet.com/docs/opik/python-sdk-reference/opik_context/index.html).
