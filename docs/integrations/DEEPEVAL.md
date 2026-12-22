# DeepEval integration: deterministic contract metric

[DeepEval](https://github.com/confident-ai/deepeval) provides an evaluation framework and custom metric interface. FrameLang complements it with deterministic output contracts. The example [`examples/integrations/deepeval_framelang_metric.py`](../../examples/integrations/deepeval_framelang_metric.py) wraps FrameLang's local validators as a DeepEval custom metric.

Install `deepeval` and `framelang-ai`. The metric returns 1.0 only when the declared FrameLang validators pass; otherwise it returns 0.0 with validator issue codes. This is a deterministic structural/contract metric, not a semantic quality score or LLM judge. Use DeepEval's other metrics for semantic properties and keep the two result types distinct.

For a full acceptance record alongside the metric score, create a FrameLang [Validation Receipt](../VALIDATION_RECEIPTS.md) after the runtime run. Store the receipt as a CI/audit artifact; do not treat a DeepEval score alone as an audit record.

See the [DeepEval custom metrics documentation](https://deepeval.com/docs/metrics-custom) and its [community metric contribution guide](https://github.com/confident-ai/deepeval/blob/main/CONTRIBUTING.md#contributing-new-metrics).
