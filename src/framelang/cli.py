"""Command-line entry point."""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path
from .adapters import OllamaAdapter, OpenAICompatibleAdapter
from .dsl import parse_task
from .errors import FrameLangError
from .ledger import AuditLedger
from .runner import FrameLangEngine
from .receipt import HumanOverride, PolicyBundle, ReceiptContext, ValidationReceipt, ReceiptError

def _load_task(path: str):
    return parse_task(Path(path).read_text(encoding="utf-8"))

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="framelang", description="Compile and run model-agnostic FrameLang task contracts")
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate", help="parse and validate a .fl task file")
    validate.add_argument("file")
    run = sub.add_parser("run", help="run a .fl task against a configured chat model")
    run.add_argument("file")
    run.add_argument("--input", "-i", default=None, help="plain-text task input")
    run.add_argument("--provider", choices=("ollama", "openai-compatible"), default="ollama")
    run.add_argument("--model", default=None)
    run.add_argument("--base-url", default=None)
    run.add_argument("--api-key-env", default="OPENAI_API_KEY")
    run.add_argument("--ledger", default=None)
    run.add_argument("--receipt-context", default=None, help="JSON file containing deployment and policy metadata for a Validation Receipt")
    run.add_argument("--receipt-output", default=None, help="write a Validation Receipt JSON artifact to this path")
    receipt = sub.add_parser("receipt", help="inspect and verify a portable validation receipt")
    receipt_sub = receipt.add_subparsers(dest="receipt_command", required=True)
    receipt_verify = receipt_sub.add_parser("verify", help="verify receipt digest and optional Ed25519 signature")
    receipt_verify.add_argument("file")
    receipt_verify.add_argument("--public-key", default=None, help="PEM-encoded Ed25519 public key")
    ledger = sub.add_parser("ledger", help="audit a local hash-chained ledger")
    ledger_sub = ledger.add_subparsers(dest="ledger_command", required=True)
    verify = ledger_sub.add_parser("verify")
    verify.add_argument("file")
    verify.add_argument("--expected-final-hash", default=None, help="independently retained final SHA-256 digest; detects tail truncation")
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            task = _load_task(args.file)
            print(json.dumps({"valid": True, "name": task.name, "driver": task.driver, "format": task.output.format, "attempts": task.budget.max_attempts}, indent=2))
            return 0
        if args.command == "receipt":
            receipt_obj = ValidationReceipt.read(args.file)
            public_key = Path(args.public_key).read_bytes() if args.public_key else None
            verification = receipt_obj.verify(public_key)
            print(json.dumps({"valid": verification.valid, "digest_valid": verification.digest_valid, "signature_valid": verification.signature_valid, "message": verification.message, "receipt_id": receipt_obj.payload["receipt_id"], "gate_decision": receipt_obj.payload["policy"]["gate_decision"], "release_gate_ready": receipt_obj.payload["completeness"]["release_gate_ready"]}, indent=2))
            return 0 if verification.valid else 2
        if args.command == "ledger":
            ok, count, message = AuditLedger(args.file).verify(expected_final_hash=args.expected_final_hash)
            print(json.dumps({"ok": ok, "records": count, "message": message}, indent=2))
            return 0 if ok else 2
        task = _load_task(args.file)
        if bool(args.receipt_context) != bool(args.receipt_output):
            raise ValueError("--receipt-context and --receipt-output must be supplied together")
        ledger_obj = AuditLedger(args.ledger) if args.ledger else None
        if args.provider == "ollama":
            adapter = OllamaAdapter(host=args.base_url or "http://localhost:11434", model=args.model or "qwen3:1.7b")
        else:
            key = os.getenv(args.api_key_env)
            adapter = OpenAICompatibleAdapter(
                base_url=args.base_url or "https://api.openai.com/v1",
                model=args.model or "gpt-4.1-mini", api_key=key,
            )
        result = FrameLangEngine(adapter, ledger=ledger_obj).run(task, args.input)
        output = result.to_dict()
        if args.receipt_context:
            context_data = json.loads(Path(args.receipt_context).read_text(encoding="utf-8"))
            context_data["policy_bundle"] = PolicyBundle(**context_data["policy_bundle"])
            if context_data.get("human_override") is not None:
                context_data["human_override"] = HumanOverride(**context_data["human_override"])
            receipt_context = ReceiptContext(**context_data)
            receipt = ValidationReceipt.from_run_result(
                result, receipt_context,
                ledger_entry_hash=ledger_obj.previous_hash if ledger_obj else None,
                ledger_sequence=ledger_obj.count if ledger_obj else None,
            )
            receipt.write(args.receipt_output)
            output["validation_receipt"] = {"path": args.receipt_output, "receipt_id": receipt.payload["receipt_id"], "sha256": receipt.digest, "release_gate_ready": receipt.payload["completeness"]["release_gate_ready"]}
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0 if result.passed else 1
    except (FrameLangError, ReceiptError, OSError, ValueError) as exc:
        print(f"framelang: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
