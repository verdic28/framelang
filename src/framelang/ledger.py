"""Append-only SHA-256 hash-chained audit ledger.

This detects tampering within a chain and can detect tail truncation when the caller
checks against an independently retained final hash. It is not a digital signature,
WORM store, or protection against an attacker who can rewrite the whole file and
recompute every hash. One instance is safe to share between threads. Multiple
processes or multiple instances writing the same file require an external lock.
"""
from __future__ import annotations
import hashlib
import hmac
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from .errors import LedgerIntegrityError

GENESIS = "0" * 64

def _canonical(record: dict[str, Any]) -> bytes:
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")

def verify_lines(lines: Iterable[str], expected_final_hash: str | None = None) -> tuple[bool, int, str]:
    previous = GENESIS
    count = 0
    for count, line in enumerate(lines, 1):
        try:
            record = json.loads(line, object_pairs_hook=_unique_object)
            if not isinstance(record, dict): return False, count, f"record {count} is not an object"
            entry_hash = record.pop("entry_hash")
            if record.get("seq") != count: return False, count, f"sequence mismatch at record {count}"
            if record.get("prev_hash") != previous: return False, count, f"broken previous-hash link at record {count}"
            expected = hashlib.sha256(_canonical(record)).hexdigest()
            if not isinstance(entry_hash, str) or not hmac.compare_digest(expected, entry_hash):
                return False, count, f"payload hash mismatch at record {count}"
            previous = entry_hash
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            return False, count, f"malformed record {count}: {type(exc).__name__}"
    if expected_final_hash is not None:
        if not isinstance(expected_final_hash, str) or len(expected_final_hash) != 64:
            return False, count, "expected_final_hash must be a 64-character SHA-256 hex digest"
        if not hmac.compare_digest(previous, expected_final_hash.lower()):
            return False, count, "final hash does not match the externally anchored digest (possible truncation or rewrite)"
    return True, count, f"verified {count} record(s)"

def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result

class AuditLedger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.previous_hash = GENESIS
        self.count = 0
        self._load_tail_state()

    def _load_tail_state(self) -> None:
        """Load and verify the current tail while holding the instance lock."""
        with self._lock:
            self.previous_hash = GENESIS
            self.count = 0
            if not self.path.exists():
                return
            lines = [x for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]
            ok, n, message = verify_lines(lines)
            if not ok:
                raise LedgerIntegrityError(message)
            self.count = n
            if lines:
                self.previous_hash = json.loads(lines[-1])["entry_hash"]

    def append(self, event: str, task: str, summary: str, verdict: str = "INFO", attempt: int | None = None) -> str:
        # A single AuditLedger instance can safely be shared by threads.
        # Multiple processes or multiple instances targeting the same path
        # still require an external/inter-process lock.
        with self._lock:
            record: dict[str, Any] = {
                "schema_version": 1,
                "seq": self.count + 1,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": str(event), "task": str(task), "attempt": attempt,
                "verdict": str(verdict), "summary": str(summary),
                "prev_hash": self.previous_hash,
            }
            digest = hashlib.sha256(_canonical(record)).hexdigest()
            record["entry_hash"] = digest
            line = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
            with self.path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())
            self.previous_hash = digest
            self.count += 1
            return digest

    def verify(self, expected_final_hash: str | None = None) -> tuple[bool, int, str]:
        with self._lock:
            if not self.path.exists():
                return verify_lines((), expected_final_hash=expected_final_hash)
            return verify_lines(
                (x for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()),
                expected_final_hash=expected_final_hash,
            )
