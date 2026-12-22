# Langfuse integration: attach validation receipt references to spans

[Langfuse](https://github.com/langfuse/langfuse-python) provides OpenTelemetry-based tracing and evaluation for LLM applications. FrameLang complements it with a portable, independently verifiable receipt for deterministic contract validation.

The current example targets the Langfuse Python SDK v5 API. Install both packages:

```bash
pip install framelang-ai 'langfuse>=5,<6'
```

Call [`examples/integrations/langfuse_receipt.py`](../../examples/integrations/langfuse_receipt.py) from inside an active `@observe` function or `start_as_current_observation` context. The helper uses `get_client().update_current_span(metadata=...)` and attaches a compact allow-listed projection: receipt ID and digest, schema version, system/task identifiers, runtime verdict, gate decision, risk tier and evidence-completeness flag.

The complete receipt should remain in your CI artifact store or audit evidence repository. The integration deliberately excludes raw prompts, raw model outputs, secrets and human waiver reasons from Langfuse metadata. It verifies the receipt's internal digest before attaching it. A digest alone is not a digital signature or an independently anchored proof of origin; configure trusted signing and key management separately when required.

The integration is optional and imports the Langfuse SDK lazily. For details, see the [Langfuse Python SDK](https://github.com/langfuse/langfuse-python) and its [Python API reference](https://python.reference.langfuse.com/langfuse).
