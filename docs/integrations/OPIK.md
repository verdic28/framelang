# Opik integration: link traces to validation receipts

[Opik](https://github.com/comet-ml/opik) provides tracing and evaluation for LLM applications. FrameLang complements it by producing a portable deterministic validation receipt. Keep the complete receipt in your artifact store; attach its identifier and digest to the active Opik trace.

Install `opik`, then call [`examples/integrations/opik_receipt.py`](../../examples/integrations/opik_receipt.py) from within an Opik tracked function. The example uses the documented `opik_context.update_current_trace(metadata=..., tags=...)` API. It deliberately does not copy prompts, raw outputs, secrets or personal data into trace metadata.

See the [Opik Python SDK documentation](https://www.comet.com/docs/opik/python-sdk-reference/opik_context/update_current_trace.html).
