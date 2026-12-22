# Security considerations and threat model

FrameLang is an orchestration and validation library. It is **not** a sandbox, antivirus product, prompt-injection firewall, formal verification system or safe-code-execution platform.

## Assets and trust boundaries

- User inputs, retrieved documents, tool outputs and model-generated outputs are untrusted.
- Model API credentials and provider endpoints are secrets/configuration; keep them in environment variables or secret stores.
- `.fl` contracts are configuration. Do not treat an unreviewed contract from an untrusted party as an authorized policy.
- Custom adapters and validators are application code and execute with the privileges of the host process.
- Audit logs can contain task names and concise validation summaries. Treat those as operational metadata.

## What the built-in scanner does

`scan_text()` checks a small set of suspicious string patterns and, for parseable Python, selected imports, built-ins and attributes. `security_static` exposes the scanner as a validator. It can be bypassed with obfuscation, dynamic behavior, alternate APIs, comments/string tricks, language features it does not model, or future attacks. It can also flag harmless text. A passing result is not a security certificate.

The static SQL check is not a SQL parser or database sandbox. It rejects obvious write/administrative keywords and multiple statements, but applications must still use a read-only database user, parameterized queries, database authorizers and least privilege.

## Never execute generated code in-process

If a workflow compiles or executes generated Python/C++/SQL, run it in a separate isolated environment. At minimum:

- use an unprivileged user and a disposable container/VM;
- disable outbound network access unless explicitly needed;
- apply CPU, memory, process-count, disk and wall-clock limits at the OS/container layer;
- mount inputs read-only and give the process a fresh temporary output directory;
- never mount credentials, SSH agents, host sockets, home directories or production data;
- use seccomp/AppArmor/SELinux or an equivalent control where available;
- destroy the environment after each task;
- validate outputs independently and review all side effects.

A `tempfile.TemporaryDirectory()` alone is not a sandbox. The historical v10.x notebook scripts compile/run C++ and execute Python subprocesses, but do not establish comprehensive OS-level isolation.

## Prompt injection

The runtime labels caller-provided data as untrusted and puts it into a separate message section. This improves clarity but cannot reliably prevent prompt injection. Do not let model output grant privileges, choose arbitrary tools, execute shell commands or override application authorization. Apply policy outside the model and validate tool arguments against allowlists.

## Audit ledger

The ledger uses SHA-256 over canonical JSON records and links each record to the previous hash. It detects record modifications, broken links, malformed lines, duplicate JSON keys and missing interior records. Tail truncation is detectable only when `verify(expected_final_hash=...)` is compared with a digest retained elsewhere. It does not provide authenticity without a signature or external trusted anchor. An attacker with write access can rewrite the entire ledger and recompute all hashes. Back up the terminal hash in a separate trust domain for stronger tamper evidence. A single `AuditLedger` instance can be shared safely between threads. Multiple processes or multiple `AuditLedger` instances writing to the same path still need an external/inter-process lock. Ledger records are not encrypted.

## Provider security

Use HTTPS for hosted endpoints. Keep API keys out of source, `.fl` files, prompts and exception messages. Rotate keys, scope them narrowly, apply provider-side spending limits and never send regulated/sensitive data without an appropriate review. A provider may retain inputs according to its own terms.

## Reporting a vulnerability

Do not publish an exploitable issue with credentials, private endpoints or sensitive data. Contact the project owner through the private reporting method configured on the GitHub repository once the repository is created and security advisories are enabled. Until then, use the repository owner's public GitHub profile to request a private contact channel.
