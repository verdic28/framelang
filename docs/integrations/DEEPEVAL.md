# DeepEval integration: deterministic contract metric

[DeepEval](https://github.com/confident-ai/deepeval) provides an evaluation framework and custom metric interface. FrameLang complements it with deterministic output contracts. The example [`examples/integrations/deepeval_framelang_metric.py`](../../examples/integrations/deepeval_framelang_metric.py) wraps FrameLang's local validators as a DeepEval custom metric.

Install `deepeval` and `framelang-ai`. The metric returns 1.0 only when the declared FrameLang validators pass; otherwise it returns 0.0 with validator issue codes. This is a deterministic structural/contract metric, not a semantic quality score or LLM judge. Use DeepEval's other metrics for semantic properties and keep the two result types distinct.

See the [DeepEval custom metrics documentation](https://deepeval.com/docs/metrics-custom).
