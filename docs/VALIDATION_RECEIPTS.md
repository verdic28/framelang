# FrameLang Validation Receipt v1

FrameLang Validation Receipt v1 is a portable JSON evidence object that binds four things:

1. **System identity** supplied by the deploying application: system ID, Git commit, deployment/environment, owner, kill-switch and rollback-test references.
2. **Execution facts** observed by FrameLang: task and contract version, model identifiers, prompt-template digest, output digest, attempts, validator failure codes, stop reason, latency and token metrics.
3. **Policy context and gate decision** supplied by the caller: risk tier, exact policy bundle ID/version/SHA-256, policy engine/version, PASS/FAIL/CONDITIONAL decision and optional human waiver.
4. **Traceability and integrity**: UTC timestamps, receipt schema version, ledger sequence/hash, canonical payload SHA-256 and optional Ed25519 signature.

The JSON Schema is [`docs/schemas/validation-receipt-v1.schema.json`](schemas/validation-receipt-v1.schema.json).

## Create a receipt

```python
from framelang import (
    AuditLedger, FrameLangEngine, HumanOverride, PolicyBundle,
    ReceiptContext, ValidationReceipt,
)

ledger = AuditLedger("artifacts/agent-ledger.jsonl")
result = FrameLangEngine(adapter, ledger=ledger).run(task, user_input)

context = ReceiptContext(
    system_id="invoice-agent-prod",
    commit_sha="0123456789abcdef0123456789abcdef01234567",  # obtain from CI, not user input
    prompt_template_sha256="<64-character-sha256-of-versioned-prompt-template>",
    risk_tier="HIGH",
    policy_bundle=PolicyBundle(
        bundle_id="invoice-approval",
        version="2026.12.1",
        sha256="<64-character-sha256-of-exact-policy-bundle>",
        engine="opa",
        engine_version="1.0.0",
    ),
    system_owner_id="team-finance-ai",
    system_owner_contact="mailto:finance-ai@example.com",
    kill_switch_ref="runbook://invoice-agent/kill-switch",
    rollback_test_ref="ci://invoice-agent/rollback-test/184",
    environment="production",
    deployment_id="deploy-184",
)

receipt = ValidationReceipt.from_run_result(
    result,
    context,
    ledger_entry_hash=ledger.previous_hash,
    ledger_sequence=ledger.count,
)
receipt.write("artifacts/validation-receipt.json")
print(receipt.digest)
```

The example placeholders must be replaced with real values. Do not put raw prompts, credentials, customer data or model outputs in the receipt. FrameLang stores only prompt-template and output hashes by default.

## Human override semantics

A human override is explicit, attributable and time-bounded. It records approver ID, reason, approval time, expiry, waiver ID and optional ticket reference. A valid override on a failed runtime result changes the **policy gate decision** to `CONDITIONAL`; it does not rewrite the runtime verdict, validation issues or failed attempt. The receipt builder rejects an override that is not yet active or has expired at receipt creation time.

An override is not a technical validation pass. The consuming release gate must decide whether `CONDITIONAL` is permitted for that risk tier and workflow.

## Create from the CLI

Supply a JSON context file (see [`examples/receipt-context.example.json`](../examples/receipt-context.example.json)) and request a receipt artifact alongside the normal run output:

```bash
framelang run tasks/invoice.fl --provider ollama --model qwen3:1.7b \
  --ledger artifacts/agent-ledger.jsonl \
  --receipt-context examples/receipt-context.example.json \
  --receipt-output artifacts/validation-receipt.json
```

The CLI links the receipt to the final ledger event. Replace all sample identifiers and hashes with values from your actual build, prompt template and evaluated policy bundle. The sample file is illustrative only.

## Verify a receipt

```bash
framelang receipt verify artifacts/validation-receipt.json
framelang receipt verify artifacts/validation-receipt.json --public-key keys/receipt-verifier.pem
```

A digest check detects changes to the payload. An Ed25519 signature can be added with `receipt.sign(private_key_pem, key_id="release-signing-2026")` and verified with the corresponding public key. Install the optional dependency with `pip install 'framelang-ai[signing]'`.

## Security and assurance boundaries

- The SHA-256 payload digest is not a signature. If an attacker can replace both the payload and digest, an unanchored receipt can be rewritten.
- Ed25519 signatures authenticate the signer only if the verifier has an independently trusted public key and key lifecycle controls.
- A hash link to a local ledger is not enough to detect full-file rewrite or tail truncation unless the final hash is independently anchored (for example, in CI attestations, a remote append-only store, or a signed release record).
- `release_gate_ready` is a completeness indicator for required references, not a compliance certification or a policy decision engine. It is false when required enterprise context or a ledger link is missing.
- System identity, commit SHA, prompt digest, risk classification, policy bundle, owner, safety-control references and human approvals are caller-supplied facts. FrameLang validates their shape; it cannot prove that the caller supplied truthful values.
- Policy engine execution and organisational approval remain outside the FrameLang runtime. The receipt records their declared identity and outcome; it does not execute OPA or certify ISO/IEC 42001 or EU AI Act compliance.
- The receipt excludes raw prompt and output content by design. Hashes support correlation/integrity checks without copying sensitive content into audit artifacts.

## Interoperability

The receipt is designed as a small evidence boundary that can be attached to CI/CD artifacts, OpenTelemetry spans, LLM observability traces or governance case-management systems. See the integration notes under `docs/integrations/`.
