# FrameLang v10.0 — Final 6-Dimension End-to-End Audit Report

**Model:** `Qwen/Qwen3-8B` (FP16 sharded across 2x GPU) | **Suite:** 12 Hard Multi-Constraint Tasks across 5 Domains | **Verdict:** **STRONG PROTOTYPE — CLOSE REMAINING GAPS BEFORE VC PITCH**

## 1. Headline Compute-Matched Results (Blind Hidden Graders)
| System | Blind Pass Rate | 95% Wilson CI | Tokens / Solved Task | Overthinking Hang Rate | Paired McNemar vs FL v10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A) Raw System-1 (Non-Thinking)** | **6/12 (50.0%)** | [25.4%, 74.6%] | 566 tok | 0.0% | FL wins 2-1 ($p = 1.0000$) |
| **B) Compute-Matched Raw System-2** | **4/12 (33.3%)** | [13.8%, 60.9%] | 4882 tok | **66.7%** | FL wins 4-1 ($p = 0.3750$) |
| **C) FrameLang v10.0 (Oracles + Soft Cap)** | **7/12 (58.3%)** | [32.0%, 80.7%] | **2647 tok** | **0.0%** | Baseline Reference |

## 2. All 6 Evaluation Dimensions
* **Fast-Path & Self-Healing:** 33.3% solved on fast System-1 Try 1; **42.9%** of escalated tasks recovered via System-2 property-oracle retries.
* **Oracle Precision:** **87.5%** (1 false positive(s) out of 8 oracle passes).
* **Reliability (`Pass^3`):** **66.7%** (2/3 tasks passed all 3 independent random seeds).
* **Adversarial Security Firewall:** **100.0%** (6/6 static attacks blocked + 2/2 live LLM prompt injections neutralized).
* **Cryptographic Audit Ledger:** **100.0%** (100% verified (29 chained records); synthetic 1-byte tamper detected: `True`).

## 3. Per-Task Breakdown
| Task | Domain | Raw Sys-1 | Raw Sys-2 | **FL v10.0** | FL Tries | FL Tok | Hidden Grader Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `PY_SUDOKU` | py | PASS | HUNG | **PASS** | 3 | 3007 | 2/2 Sudoku invariant trials passed |
| `PY_MATRIX_INV` | py | FAIL | HUNG | **FAIL** | 3 | 2681 | AssertionError: 4x4 error at (0,0): 0.0 [at: ass |
| `PY_NQUEENS_BLK` | py | PASS | HUNG | **PASS** | 1 | 184 | n=8 blocked + impossible n=4 verified |
| `PY_DAG_SCHED` | py | PASS | HUNG | **FAIL** | 3 | 2827 | AssertionError: got (True, ['T5', 'T2', 'T1', 'T |
| `MATH_EMI_LAW` | math | PASS | PASS | **PASS** | 1 | 230 | exact EMI + interest + m1p verified |
| `MATH_ODE_RK4` | math | PASS | HUNG | **PASS** | 1 | 272 | 2/2 analytical RK4 benchmarks verified (<1e-5) |
| `CPP_GRID_BFS` | cpp | FAIL | HUNG | **PASS** | 2 | 2390 | Valid grid path (dist=8) | Returned -1 cleanly |
| `CPP_EXPR_EVAL` | cpp | FAIL | HUNG | **FAIL** | 3 | 3303 | g++ error: /tmp/tmpk1dgqp31/main.cpp: In functio |
| `SQL_TOP2_TIES` | sql | FAIL | PASS | **FAIL** | 1 | 60 | Row count 2 != 5: [('U1', 1, 500.0, 1), ('U1', 3 |
| `SQL_RUN_BAL` | sql | PASS | PASS | **PASS** | 1 | 81 | SQLite3 running balance verified (6 rows) |
| `JSON_DAG_CP` | json | FAIL | PASS | **PASS** | 2 | 1123 | Valid DAG JSON (critical_path=18) |
| `JSON_PORTFOLIO` | json | FAIL | HUNG | **FAIL** | 3 | 2373 | weighted_return_pct=10.23 != exact 10.16 |
