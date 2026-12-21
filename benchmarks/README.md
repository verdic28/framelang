# Benchmark artifacts and interpretation

## Evidence provenance

All v10.0 and v10.1 files in this directory and `assets/` were copied from the uploaded `framelang_v10_1_proof.zip`. The original v10.0 Kaggle script, v10.0 Colab script and v10.1 Kaggle re-certification script are preserved under `research/originals/`.

The scripts and metrics are evidence supplied by the project author. The package build process did not independently rerun Qwen3-8B inference, recreate the Kaggle environment, or verify the hidden graders. The metrics should be attributed to the uploaded audit reports, not described as independently reproduced by FrameLang 0.1.0.

## v10.1 setup and task scope

- Model: `Qwen/Qwen3-8B`.
- Precision: FP16, sharded across 2× NVIDIA T4 GPUs.
- Evaluation size: 12 hard tasks over Python, mathematics, C++, SQL and JSON.
- Sampling: Raw System-1 and Raw System-2 baselines plus the v10.0 and patched v10.1 controller.
- v10.1 reports a raw System-2 completion cap of 1,800 tokens; its controller uses the Qwen/Transformers-specific soft-thinking budget for repair calls.
- Results are specific to the tested prompts, hidden graders, provider/model revision, tokenizer, sampling settings and hardware setup.

## Reported results

| System | Passes | Pass rate | 95% Wilson CI | Tokens per solved task | Hang rate |
|---|---:|---:|---:|---:|---:|
| Raw System-1 | 6/12 | 50.0% | 25.4–74.6% | 566 | 0.0% |
| Raw System-2 | 4/12 | 33.3% | 13.8–60.9% | 4,882 | 66.7% |
| FrameLang v10.0 | 7/12 | 58.3% | 32.0–80.7% | 2,647 | 0.0% |
| FrameLang v10.1 | 9/12 | 75.0% | 46.8–91.1% | 1,638 | 0.0% |

Paired exact McNemar values as printed in the report: v10.1 vs raw System-1 `p=0.2500`; v10.1 vs raw System-2 `p=0.0625`. The latter is not below the conventional 0.05 threshold. The sample is too small to claim statistical significance or broad generalization.

## Remaining v10.1 failures

- `PY_MATRIX_INV`: `IndexError` in the candidate implementation.
- `CPP_EXPR_EVAL`: compilation failure due to helper function declaration/scope (`apply_op` not declared).
- `JSON_PORTFOLIO`: `weighted_return_pct` discrepancy (`7.65` reported by candidate versus `7.58` expected in the hidden check).

## What changed in v10.1

The supplied patch refined C++ compiler/path validation, added SQL group-completeness checking for top-two-per-user ties, and adjusted the orchestration to try a no-thinking fast path first before escalating to a formal repair contract. The SQL check explicitly requires every distinct user to appear and caps each user's rows at two, closing the earlier global `LIMIT 2` false positive.

## Limits to citing these numbers

- `N=12` yields wide confidence intervals.
- Only one model family and one hardware/quantization configuration are represented here.
- The hidden graders and tasks are task-author-controlled; third parties have not independently audited them in this release.
- A 0/12 hang result does not establish that the runtime cannot hang on other models/tasks.
- “100% oracle precision” means zero false positives among nine oracle-accepted candidates in this audit; it is not a universal precision estimate.
- “100% security” means all of the tiny audit's reported test cases were blocked, not that the system is secure against unknown attacks.
- The audit ledger's 29-record chain and one-byte tamper demonstration do not prove non-repudiation or protection against a full rewrite by a file owner.
- The activation-steering ablation mentioned in a separate launch-draft discussion is not contained in the supplied report/result bundle and is not claimed here.
- The original scripts depend on notebook globals and GPU/provider tooling; they are not the same thing as the CPU-only package tests.

Use these results as a motivating prototype signal and an invitation to reproduce/extend the evaluation—not as an accuracy or safety warranty.
