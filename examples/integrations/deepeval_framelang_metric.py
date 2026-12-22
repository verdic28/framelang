""""Use FrameLang deterministic validators as a DeepEval custom metric.

Install: pip install deepeval framelang-ai
This is a deterministic contract metric, not an LLM-as-a-judge metric.
"""
from __future__ import annotations

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase

from framelang import OutputSpec, TaskSpec, ValidatorRegistry


class FrameLangContractMetric(BaseMetric):
    def __init__(self, task: TaskSpec, threshold: float | None = 1.0):
        self.task = task
        self.threshold = threshold
        self.score = 0.0
        self.success = False
        self.reason = ""
        self.error = None
        self.verbose_logs = None

    @property
    def __name__(self) -> str:
        return f"FrameLangContract[{self.task.name}]"

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        # Accept DeepEval's optional internal keyword arguments so the metric can
        # run both directly and through evaluate()/assert_test() orchestration.
        report = ValidatorRegistry().validate(test_case.actual_output or "", self.task)
        self.score = 1.0 if report.ok else 0.0
        self.reason = "All declared FrameLang validators passed." if report.ok else "; ".join(
            f"{issue.code}: {issue.message}" for issue in report.issues
        )
        self.success = self.is_successful()
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        # The underlying validators are local and deterministic; no network call.
        return self.measure(test_case, *args, **kwargs)


if __name__ == "__main__":
    from deepeval import assert_test

    contract = TaskSpec(
        name="invoice-json",
        prompt="Return a JSON invoice object.",
        output=OutputSpec(format="json", schema={
            "type": "object",
            "required": ["invoice_id", "total"],
            "properties": {"invoice_id": {"type": "string"}, "total": {"type": "number", "minimum": 0}},
        }),
    )
    test_case = LLMTestCase(input="Extract invoice 123 for 42.00", actual_output='{"invoice_id":"123","total":42}')
    assert_test(test_case, [FrameLangContractMetric(contract)])
