import json
import pytest
from framelang.ledger import AuditLedger, verify_lines
from framelang.errors import LedgerIntegrityError

def test_append_and_verify(tmp_path):
    path = tmp_path / "audit.jsonl"
    ledger = AuditLedger(path)
    ledger.append("attempt", "demo", "tokens=10", "PASS", 1)
    ledger.append("complete", "demo", "attempts=1", "PASS")
    ok, count, message = verify_lines(path.read_text().splitlines())
    assert ok and count == 2 and "verified 2" in message

def test_tamper_detected(tmp_path):
    path = tmp_path / "audit.jsonl"
    ledger = AuditLedger(path)
    ledger.append("event", "task", "safe")
    record = json.loads(path.read_text())
    record["summary"] = "tampered"
    path.write_text(json.dumps(record) + "\n")
    ok, count, _ = verify_lines(path.read_text().splitlines())
    assert not ok and count == 1
    with pytest.raises(LedgerIntegrityError):
        AuditLedger(path)

def test_restart_continues_verified_chain(tmp_path):
    path = tmp_path / "chain.jsonl"
    first = AuditLedger(path)
    first.append("one", "task", "a")
    second = AuditLedger(path)
    assert second.count == 1
    second.append("two", "task", "b")
    assert verify_lines(path.read_text().splitlines())[0]

def test_empty_ledger_verifies():
    assert verify_lines([]) == (True, 0, "verified 0 record(s)")


def test_external_final_hash_detects_tail_truncation(tmp_path):
    ledger = AuditLedger(tmp_path / "anchor.jsonl")
    ledger.append("event", "task", "one")
    final_hash = ledger.append("event", "task", "two")
    lines = ledger.path.read_text(encoding="utf-8").splitlines()
    assert verify_lines(lines, expected_final_hash=final_hash)[0]
    assert not verify_lines(lines[:1], expected_final_hash=final_hash)[0]

def test_ledger_rejects_duplicate_json_keys():
    ok, count, message = verify_lines(['{"seq":1,"seq":1}'])
    assert not ok and count == 1 and "malformed" in message
