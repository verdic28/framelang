"""Portable, versioned validation receipts for FrameLang executions.

A receipt separates runtime-observed facts from caller-supplied governance context.
Its SHA-256 digest detects accidental or malicious modification only when the
expected digest is retained independently. Optional Ed25519 signatures provide
public-key verification when the ``cryptography`` extra is installed.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

RECEIPT_SCHEMA_VERSION = "1.0"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$", re.IGNORECASE)
_DECISIONS = {"PASS", "FAIL", "CONDITIONAL"}
_RISK_TIERS = {"LOW", "MEDIUM", "HIGH", "CRITICAL", "UNCLASSIFIED"}


class ReceiptError(ValueError):
    """A validation receipt is malformed or cannot be verified."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _parse_utc(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value:
        raise ReceiptError(f"{field_name} must be a non-empty UTC timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ReceiptError(f"{field_name} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None or parsed.utcoffset().total_seconds() != 0:
        raise ReceiptError(f"{field_name} must include UTC timezone information")


def canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    """Serialize a JSON object deterministically (FrameLang canonical JSON v1)."""
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ReceiptError(f"receipt contains a non-JSON or non-finite value: {exc}") from exc


def sha256_json(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _require_text(value: Any, name: str, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if not isinstance(value, str) or not value.strip():
        raise ReceiptError(f"{name} must be a non-empty string" + (" or null" if optional else ""))


def _require_sha(value: Any, name: str, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ReceiptError(f"{name} must be a lowercase 64-character SHA-256 hex digest" + (" or null" if optional else ""))


@dataclass(frozen=True)
class PolicyBundle:
    bundle_id: str
    version: str
    sha256: str
    engine: str = "custom"
    engine_version: str | None = None

    def __post_init__(self) -> None:
        _require_text(self.bundle_id, "policy_bundle.bundle_id")
        _require_text(self.version, "policy_bundle.version")
        _require_sha(self.sha256, "policy_bundle.sha256")
        _require_text(self.engine, "policy_bundle.engine")
        _require_text(self.engine_version, "policy_bundle.engine_version", optional=True)


@dataclass(frozen=True)
class HumanOverride:
    approver_id: str
    reason: str
    approved_at: str
    expires_at: str
    waiver_id: str
    ticket_ref: str | None = None

    def __post_init__(self) -> None:
        for name in ("approver_id", "reason", "waiver_id"):
            _require_text(getattr(self, name), f"override.{name}")
        _parse_utc(self.approved_at, "override.approved_at")
        _parse_utc(self.expires_at, "override.expires_at")
        if datetime.fromisoformat(self.expires_at.replace("Z", "+00:00")) <= datetime.fromisoformat(self.approved_at.replace("Z", "+00:00")):
            raise ReceiptError("override.expires_at must be later than approved_at")
        _require_text(self.ticket_ref, "override.ticket_ref", optional=True)


@dataclass(frozen=True)
class ReceiptContext:
    """Governance/application facts supplied by the caller, not inferred by FrameLang."""
    system_id: str
    commit_sha: str | None
    prompt_template_sha256: str
    risk_tier: str
    policy_bundle: PolicyBundle
    system_owner_id: str | None = None
    system_owner_contact: str | None = None
    kill_switch_ref: str | None = None
    rollback_test_ref: str | None = None
    human_override: HumanOverride | None = None
    environment: str | None = None
    deployment_id: str | None = None
    additional_context: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_text(self.system_id, "system_id")
        if self.commit_sha is not None and (not isinstance(self.commit_sha, str) or not _COMMIT_RE.fullmatch(self.commit_sha)):
            raise ReceiptError("commit_sha must be a 40- or 64-character hexadecimal Git commit SHA, or null")
        _require_sha(self.prompt_template_sha256, "prompt_template_sha256")
        if not isinstance(self.risk_tier, str) or self.risk_tier.upper() not in _RISK_TIERS:
            raise ReceiptError(f"risk_tier must be one of {sorted(_RISK_TIERS)}")
        if not isinstance(self.policy_bundle, PolicyBundle):
            raise ReceiptError("policy_bundle must be a PolicyBundle")
        for name in ("system_owner_id", "system_owner_contact", "kill_switch_ref", "rollback_test_ref", "environment", "deployment_id"):
            _require_text(getattr(self, name), name, optional=True)
        if self.human_override is not None and not isinstance(self.human_override, HumanOverride):
            raise ReceiptError("human_override must be HumanOverride or None")
        if not isinstance(self.additional_context, Mapping):
            raise ReceiptError("additional_context must be a mapping")


@dataclass(frozen=True)
class ReceiptVerification:
    valid: bool
    digest_valid: bool
    signature_valid: bool | None
    message: str


class ValidationReceipt:
    """A JSON-serializable validation receipt with integrity and optional signature."""

    def __init__(self, payload: Mapping[str, Any], integrity: Mapping[str, Any]):
        self.payload = dict(payload)
        self.integrity = dict(integrity)
        self.validate_structure()

    @classmethod
    def from_run_result(
        cls,
        run_result: Any,
        context: ReceiptContext,
        *,
        contract_version: str | None = None,
        ledger_entry_hash: str | None = None,
        ledger_sequence: int | None = None,
        receipt_id: str | None = None,
    ) -> "ValidationReceipt":
        if not hasattr(run_result, "to_dict") or not callable(run_result.to_dict):
            raise ReceiptError("run_result must be a FrameLang RunResult-like object with to_dict()")
        result = run_result.to_dict()
        validation = result.get("validation") or {}
        attempts = result.get("attempts") or []
        model_names = sorted({str(a.get("model")) for a in attempts if a.get("model")})
        # Keep evidence useful while excluding raw prompts, outputs and provider error text.
        safe_attempts = []
        for attempt in attempts:
            adapter_error = attempt.get("adapter_error")
            safe_attempts.append({
                "number": attempt.get("number"),
                "passed": attempt.get("passed"),
                "output_sha256": hashlib.sha256(str(attempt.get("output", "")).encode("utf-8")).hexdigest(),
                "issue_codes": sorted({str(issue.get("code")) for issue in (attempt.get("issues") or []) if issue.get("code")}),
                "model": attempt.get("model"),
                "output_tokens": attempt.get("output_tokens"),
                "token_count_is_estimate": attempt.get("token_count_is_estimate"),
                "latency_seconds": attempt.get("latency_seconds"),
                "finish_reason": attempt.get("finish_reason"),
                "adapter_error_type": str(adapter_error).split(":", 1)[0] if adapter_error else None,
            })
        failure_codes = sorted({str(issue.get("code")) for a in attempts for issue in (a.get("issues") or []) if issue.get("code")})
        if not failure_codes:
            failure_codes = sorted({str(issue.get("code")) for issue in validation.get("issues", []) if issue.get("code")})
        decision = "PASS" if bool(result.get("passed")) else "FAIL"
        override = context.human_override
        if override is not None:
            now = datetime.now(timezone.utc)
            approved = datetime.fromisoformat(override.approved_at.replace("Z", "+00:00"))
            expires = datetime.fromisoformat(override.expires_at.replace("Z", "+00:00"))
            if approved > now or expires <= now:
                raise ReceiptError("human override must be approved and unexpired when the receipt is issued")
            if decision == "FAIL":
                decision = "CONDITIONAL"
        if ledger_entry_hash is not None:
            _require_sha(ledger_entry_hash, "ledger_entry_hash")
        if ledger_sequence is not None and (isinstance(ledger_sequence, bool) or not isinstance(ledger_sequence, int) or ledger_sequence < 1):
            raise ReceiptError("ledger_sequence must be a positive integer")
        if (ledger_entry_hash is None) != (ledger_sequence is None):
            raise ReceiptError("ledger_entry_hash and ledger_sequence must be supplied together")

        payload = {
            "receipt_schema_version": RECEIPT_SCHEMA_VERSION,
            "receipt_id": receipt_id or f"flr_{hashlib.sha256((context.system_id + _utc_now()).encode()).hexdigest()[:24]}",
            "issued_at": _utc_now(),
            "system": {
                "system_id": context.system_id,
                "commit_sha": context.commit_sha,
                "deployment_id": context.deployment_id,
                "environment": context.environment,
                "owner": {"owner_id": context.system_owner_id, "contact": context.system_owner_contact},
                "safety_controls": {"kill_switch_ref": context.kill_switch_ref, "rollback_test_ref": context.rollback_test_ref},
            },
            "execution": {
                "task_name": result.get("task_name"),
                "contract_version": contract_version or result.get("metadata", {}).get("contract_version"),
                "prompt_template_sha256": context.prompt_template_sha256,
                "model": result.get("model"),
                "model_versions_observed": model_names,
                "output_sha256": hashlib.sha256(str(result.get("output", "")).encode("utf-8")).hexdigest(),
                "attempt_count": len(attempts),
                "attempts": safe_attempts,
                "runtime_verdict": "PASS" if bool(result.get("passed")) else "FAIL",
                "failure_codes": failure_codes,
                "stop_reason": result.get("stop_reason"),
                "metrics": {
                    "elapsed_seconds": result.get("elapsed_seconds"),
                    "total_output_tokens": result.get("total_output_tokens"),
                    "token_count_is_estimate": result.get("token_count_is_estimate"),
                    "attempt_latency_seconds": [a.get("latency_seconds") for a in attempts],
                    "attempt_output_tokens": [a.get("output_tokens") for a in attempts],
                },
            },
            "policy": {
                "risk_tier": context.risk_tier.upper(),
                "bundle": asdict(context.policy_bundle),
                "gate_decision": decision,
                "override": asdict(override) if override else None,
            },
            "traceability": {
                "timestamp_utc": _utc_now(),
                "receipt_schema_version": RECEIPT_SCHEMA_VERSION,
                "ledger": {"entry_hash": ledger_entry_hash, "sequence": ledger_sequence},
                "additional_context": dict(context.additional_context),
            },
        }
        missing = []
        for path, value in (
            ("system.commit_sha", context.commit_sha),
            ("system.owner.owner_id", context.system_owner_id),
            ("system.safety_controls.kill_switch_ref", context.kill_switch_ref),
            ("system.safety_controls.rollback_test_ref", context.rollback_test_ref),
            ("traceability.ledger.entry_hash", ledger_entry_hash),
        ):
            if value is None:
                missing.append(path)
        payload["completeness"] = {"release_gate_ready": not missing, "missing_fields": missing}
        digest = sha256_json(payload)
        integrity = {"algorithm": "sha256-canonical-json-v1", "payload_sha256": digest, "signature": None}
        return cls(payload, integrity)

    @property
    def digest(self) -> str:
        return str(self.integrity["payload_sha256"])

    def to_dict(self) -> dict[str, Any]:
        return {"payload": self.payload, "integrity": self.integrity}

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, indent=indent, allow_nan=False) + "\n"

    def write(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(self.to_json(), encoding="utf-8")
        return destination

    @classmethod
    def read(cls, path: str | Path) -> "ValidationReceipt":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ReceiptError(f"could not read receipt: {exc}") from exc
        if not isinstance(data, dict) or set(data) != {"payload", "integrity"}:
            raise ReceiptError("receipt file must contain exactly payload and integrity objects")
        return cls(data["payload"], data["integrity"])

    def validate_structure(self) -> None:
        if not isinstance(self.payload, dict) or not isinstance(self.integrity, dict):
            raise ReceiptError("payload and integrity must be JSON objects")
        if self.payload.get("receipt_schema_version") != RECEIPT_SCHEMA_VERSION:
            raise ReceiptError(f"unsupported receipt schema version: {self.payload.get('receipt_schema_version')!r}")
        for key in ("receipt_id", "issued_at"):
            _require_text(self.payload.get(key), key)
        _parse_utc(self.payload["issued_at"], "issued_at")
        if self.integrity.get("algorithm") != "sha256-canonical-json-v1":
            raise ReceiptError("unsupported integrity algorithm")
        _require_sha(self.integrity.get("payload_sha256"), "integrity.payload_sha256")
        if not isinstance(self.payload.get("system"), dict) or not isinstance(self.payload.get("execution"), dict) or not isinstance(self.payload.get("policy"), dict) or not isinstance(self.payload.get("traceability"), dict):
            raise ReceiptError("receipt is missing required system, execution, policy or traceability objects")
        if self.payload["policy"].get("gate_decision") not in _DECISIONS:
            raise ReceiptError("policy.gate_decision must be PASS, FAIL or CONDITIONAL")
        if not isinstance(self.payload.get("completeness"), dict) or not isinstance(self.payload["completeness"].get("missing_fields"), list):
            raise ReceiptError("receipt completeness metadata is malformed")

    def verify(self, public_key_pem: bytes | str | None = None) -> ReceiptVerification:
        expected = sha256_json(self.payload)
        digest_valid = expected == self.integrity.get("payload_sha256")
        signature = self.integrity.get("signature")
        signature_valid: bool | None = None
        if signature is not None:
            if public_key_pem is None:
                signature_valid = None
            else:
                try:
                    from cryptography.hazmat.primitives import serialization
                    key_bytes = public_key_pem.encode("utf-8") if isinstance(public_key_pem, str) else public_key_pem
                    public_key = serialization.load_pem_public_key(key_bytes)
                    if signature.get("algorithm") != "ed25519":
                        raise ReceiptError("unsupported signature algorithm")
                    public_key.verify(base64.b64decode(signature["value"], validate=True), canonical_json_bytes(self.payload))
                    signature_valid = True
                except ImportError as exc:
                    raise ReceiptError("signature verification requires `pip install framelang-ai[signing]`") from exc
                except Exception:
                    signature_valid = False
        valid = digest_valid and signature_valid is not False
        message = "receipt digest verified" if digest_valid else "receipt digest mismatch"
        if signature is not None:
            message += "; signature verified" if signature_valid is True else ("; signature present but public key not supplied" if signature_valid is None else "; signature verification failed")
        return ReceiptVerification(valid, digest_valid, signature_valid, message)

    def sign(self, private_key_pem: bytes | str, *, key_id: str) -> "ValidationReceipt":
        _require_text(key_id, "key_id")
        try:
            from cryptography.hazmat.primitives import serialization
            key_bytes = private_key_pem.encode("utf-8") if isinstance(private_key_pem, str) else private_key_pem
            private_key = serialization.load_pem_private_key(key_bytes, password=None)
            signature = private_key.sign(canonical_json_bytes(self.payload))
        except ImportError as exc:
            raise ReceiptError("signing requires `pip install framelang-ai[signing]`") from exc
        except Exception as exc:
            raise ReceiptError(f"could not sign receipt: {exc}") from exc
        integrity = dict(self.integrity)
        integrity["signature"] = {"algorithm": "ed25519", "key_id": key_id, "value": base64.b64encode(signature).decode("ascii")}
        return ValidationReceipt(self.payload, integrity)
