# Security policy

FrameLang processes untrusted model output. Its regular-expression and Python-AST scanner is a heuristic review aid, **not a sandbox, security boundary, or proof that code is safe**. Do not execute model-generated code, SQL, shell commands, templates, or notebooks with production credentials or privileges merely because a validator passed.

## Supported versions

Security reports are accepted for the latest released version on the `main` branch. Alpha releases may change their APIs and security behaviour.

## Reporting a vulnerability

Please do not publish an exploitable vulnerability in a public issue. Use GitHub's private vulnerability reporting feature for this repository when available. If that feature is not enabled, contact the maintainer through the public GitHub profile at <https://github.com/verdic28> and include:

- affected FrameLang version and environment;
- a minimal proof of concept that does not expose real secrets or data;
- expected versus observed behaviour;
- any known preconditions or mitigations.

Do not include API keys, private prompts, customer data, or live exploit payloads against third-party systems. We will acknowledge reports and coordinate a fix and disclosure timeline in good faith; no response-time guarantee is made by this alpha project.

## Deployment guidance

Use least-privilege credentials, provider-side spend limits, request/time/output caps, network restrictions, and a dedicated OS/container sandbox for any executable candidate. Treat prompt-injection text and user-provided `.fl` contracts as untrusted data. Anchor audit-ledger hashes outside the machine if tamper evidence matters; the local hash chain is not a digital signature and cannot prevent a privileged attacker from rewriting the entire file.
