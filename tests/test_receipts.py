from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from framelang.receipt import (
    HumanOverride, PolicyBundle, ReceiptContext, ReceiptError, ValidationReceipt,
)


def _sha(ch: str = "a") -> str:
    return ch * 64


def _run_result(passed: bool = True):
    return SimpleNamespace(to_dict=lambda: {
        "task_name": "classify_invoice",
        "passed": passed,
        "output": '{"amount": 42}',
        "model": "qwen3:1.7b",
        "attempts": [
            {"number": 1, "passed": passed, "output": '{"amount": 42}', "issues": [],
             "model": "qwen3:1.7b", "output_tokens": 12, "token_count_is_estimate": False,
             "latency_seconds": 0.25, "finish_reason": "stop", "adapter_error": None}
        ],
        "total_output_tokens": 12,
        "token_count_is_estimate": False,
        "elapsed_seconds": 0.3,
        "stop_reason": "validated" if passed else "max_attempts_reached",
        "validation": {"ok": passed, "issues": [] if passed else [{"code": "schema_invalid", "message": "bad"}], "details": {}},
        "metadata": {"contract_version": "2.1", "driver": "test"},
    })


def _context(**kwargs):
    values = dict(
        system_id="invoice-agent-prod",
        commit_sha="a" * 40,
        prompt_template_sha256=_sha("b"),
        risk_tier="HIGH",
        policy_bundle=PolicyBundle("invoice-approval", "2026.12", _sha("c"), "opa", "1.0.0"),
        system_owner_id="team-finance-ai",
        system_owner_contact="mailto:finance-ai@example.invalid",
        kill_switch_ref="runbook://invoice-agent/kill-switch",
        rollback_test_ref="ci://invoice-agent/rollback-test/184",
        environment="production",
        deployment_id="deploy-184",
    )
    values.update(kwargs)
    return ReceiptContext(**values)


def test_receipt_contains_hiral_requested_evidence_fields():
    receipt = ValidationReceipt.from_run_result(_run_result(), _context(), ledger_entry_hash=_sha("d"), ledger_sequence=2)
    p = receipt.payload
    assert p["system"]["system_id"] == "invoice-agent-prod"
    assert p["system"]["commit_sha"] == "a" * 40
    assert p["execution"]["prompt_template_sha256"] == _sha("b")
    assert p["execution"]["contract_version"] == "2.1"
    assert p["policy"]["risk_tier"] == "HIGH"
    assert p["policy"]["bundle"]["engine_version"] == "1.0.0"
    assert p["policy"]["gate_decision"] == "PASS"
    assert p["system"]["owner"]["owner_id"] == "team-finance-ai"
    assert p["system"]["safety_controls"]["kill_switch_ref"].startswith("runbook:")
    assert p["traceability"]["ledger"]["entry_hash"] == _sha("d")
    assert p["execution"]["output_sha256"] == __import__("hashlib").sha256(b'{"amount": 42}').hexdigest()
    assert "output" not in p["execution"]["attempts"][0]
    assert '{"amount": 42}' not in json.dumps(p)  # raw model output is deliberately excluded from receipts
    assert p["completeness"]["release_gate_ready"] is True


def test_missing_enterprise_fields_are_explicitly_marked_not_fabricated():
    context = _context(commit_sha=None, system_owner_id=None, kill_switch_ref=None, rollback_test_ref=None)
    receipt = ValidationReceipt.from_run_result(_run_result(), context)
    assert receipt.payload["completeness"]["release_gate_ready"] is False
    assert "system.commit_sha" in receipt.payload["completeness"]["missing_fields"]
    assert receipt.payload["system"]["commit_sha"] is None


def test_failed_runtime_is_fail_without_override():
    receipt = ValidationReceipt.from_run_result(_run_result(False), _context())
    assert receipt.payload["execution"]["runtime_verdict"] == "FAIL"
    assert receipt.payload["policy"]["gate_decision"] == "FAIL"
    assert "schema_invalid" in receipt.payload["execution"]["failure_codes"]


def test_valid_human_override_changes_gate_not_runtime_verdict():
    now = datetime.now(timezone.utc)
    override = HumanOverride("approver-17", "manual review accepted", now.isoformat(), (now + timedelta(hours=2)).isoformat(), "waiver-55", "INC-123")
    receipt = ValidationReceipt.from_run_result(_run_result(False), _context(human_override=override))
    assert receipt.payload["execution"]["runtime_verdict"] == "FAIL"
    assert receipt.payload["policy"]["gate_decision"] == "CONDITIONAL"
    assert receipt.payload["policy"]["override"]["approver_id"] == "approver-17"


def test_expired_override_is_rejected_at_receipt_creation():
    old = datetime.now(timezone.utc) - timedelta(days=2)
    override = HumanOverride("approver-17", "expired", old.isoformat(), (old + timedelta(hours=1)).isoformat(), "waiver-old")
    with pytest.raises(ReceiptError, match="unexpired"):
        ValidationReceipt.from_run_result(_run_result(False), _context(human_override=override))


def test_override_expiry_must_follow_approval():
    now = datetime.now(timezone.utc)
    with pytest.raises(ReceiptError, match="later"):
        HumanOverride("a", "r", now.isoformat(), (now - timedelta(seconds=1)).isoformat(), "w")


def test_receipt_roundtrip_and_digest_verification(tmp_path):
    receipt = ValidationReceipt.from_run_result(_run_result(), _context())
    path = receipt.write(tmp_path / "receipt.json")
    loaded = ValidationReceipt.read(path)
    result = loaded.verify()
    assert result.valid and result.digest_valid
    assert loaded.to_dict() == receipt.to_dict()


def test_receipt_detects_payload_tampering():
    receipt = ValidationReceipt.from_run_result(_run_result(), _context())
    data = receipt.to_dict()
    data["payload"]["system"]["system_id"] = "tampered"
    loaded = ValidationReceipt(data["payload"], data["integrity"])
    assert not loaded.verify().valid


def test_receipt_rejects_unknown_schema_version():
    receipt = ValidationReceipt.from_run_result(_run_result(), _context())
    data = receipt.to_dict()
    data["payload"]["receipt_schema_version"] = "99.0"
    with pytest.raises(ReceiptError, match="unsupported"):
        ValidationReceipt(data["payload"], data["integrity"])


def test_policy_bundle_hash_must_be_sha256():
    with pytest.raises(ReceiptError, match="SHA-256"):
        PolicyBundle("p", "1", "not-a-hash")


def test_commit_sha_format_is_checked():
    with pytest.raises(ReceiptError, match="commit_sha"):
        _context(commit_sha="1234")


def test_prompt_hash_is_checked():
    with pytest.raises(ReceiptError, match="prompt_template_sha256"):
        _context(prompt_template_sha256="xyz")


def test_ledger_hash_and_sequence_must_be_paired():
    with pytest.raises(ReceiptError, match="supplied together"):
        ValidationReceipt.from_run_result(_run_result(), _context(), ledger_entry_hash=_sha("d"))


def test_nonfinite_extra_context_is_rejected():
    context = _context(additional_context={"bad": float("nan")})
    with pytest.raises(ReceiptError, match="non-JSON or non-finite"):
        ValidationReceipt.from_run_result(_run_result(), context)


def test_ed25519_signature_roundtrip():
    serialization = pytest.importorskip("cryptography.hazmat.primitives.serialization")
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    private = Ed25519PrivateKey.generate()
    private_pem = private.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_pem = private.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    receipt = ValidationReceipt.from_run_result(_run_result(), _context()).sign(private_pem, key_id="test-key-1")
    assert receipt.verify().valid
    verified = receipt.verify(public_pem)
    assert verified.valid and verified.signature_valid is True


def test_bad_ed25519_signature_fails_verification():
    serialization = pytest.importorskip("cryptography.hazmat.primitives.serialization")
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    first, second = Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()
    pem = first.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    other_public = second.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    receipt = ValidationReceipt.from_run_result(_run_result(), _context()).sign(pem, key_id="key")
    assert receipt.verify(other_public).valid is False
