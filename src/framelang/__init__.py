"""FrameLang: deterministic contracts and orchestration for model-driven work."""
from .dsl import parse_task
from .errors import AdapterError, NonRetryableAdapterError
from .ledger import AuditLedger, verify_lines
from .models import BudgetSpec, GenerationSpec, OutputSpec, RetrySpec, TaskSpec
from .runner import AttemptResult, FrameLangEngine, RunResult
from .receipt import (HumanOverride, PolicyBundle, ReceiptContext, ReceiptError, ReceiptVerification, ValidationReceipt)
from .validators import (
    FunctionValidator, JSONSchemaValidator, JSONValidator, ValidationIssue,
    ValidationReport, ValidatorRegistry,
)

__version__ = "0.1.4"
__all__ = [
    "__version__", "parse_task", "AdapterError", "NonRetryableAdapterError", "TaskSpec", "BudgetSpec", "GenerationSpec",
    "OutputSpec", "RetrySpec", "FrameLangEngine", "RunResult", "AttemptResult",
    "AuditLedger", "verify_lines", "ValidatorRegistry", "FunctionValidator",
    "ValidationReceipt", "ReceiptContext", "PolicyBundle", "HumanOverride", "ReceiptVerification", "ReceiptError",
    "JSONValidator", "JSONSchemaValidator", "ValidationIssue", "ValidationReport",
]
