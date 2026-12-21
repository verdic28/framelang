# FrameLang v10.1 — Final Re-Certification Report (`Qwen/Qwen3-8B`, FP16 2×T4, N=12)

**Verdict:** **STRONG LIFT — REVIEW REMAINING EDGE CASES**

## 1. 4-Way Compute-Matched Progression (Blind Hidden Graders)
| System | Blind Pass Rate | 95% Wilson CI | Tokens / Solved Task | Hang Rate | Paired McNemar vs v10.1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Raw Sys-1 (Non-Thinking)** | **6/12 (50.0%)** | [25.4%, 74.6%] | 566 tok | 0.0% | v10.1 wins 3-0 ($p = 0.2500$) |
| **Raw Sys-2 (1800 Cap)** | **4/12 (33.3%)** | [13.8%, 60.9%] | 4882 tok | 66.7% | v10.1 wins 5-0 ($p = 0.0625$) |
| **FrameLang v10.0 (Before Patch)** | **7/12 (58.3%)** | [32.0%, 80.7%] | 2647 tok | 0.0% | Previous iteration |
| **FrameLang v10.1 (Patched)** | **9/12 (75.0%)** | [46.8%, 91.1%] | **1638 tok** | **0.0%** | **Reference** |

## 2. Upgraded Reliability & Efficiency Metrics
* **Fast-Path Hit Rate:** **50.0%** solved on Try 1 (zero System-2 overhead) | **Escalation Recovery Rate:** **50.0%** (3/6).
* **Oracle Precision:** **100.0%** (0 false positive(s) out of 9 passes).
* **Consistency (`Pass^3`):** **66.7%** | **Security Firewall:** **100.0%** | **SHA-256 Audit Ledger:** **100.0%**.

## 3. Per-Task Comparison
| Task | Domain | Raw Sys-1 | Raw Sys-2 | v10.0 | **v10.1** | Tries | Tok | Hidden Grader Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `PY_SUDOKU` | py | PASS | HUNG | PASS | **PASS** | 1 | 388 | 2/2 Sudoku invariant trials passed |
| `PY_MATRIX_INV` | py | FAIL | HUNG | FAIL | **FAIL** | 3 | 3010 | IndexError: list index out of range [at: A[i |
| `PY_NQUEENS_BLK` | py | PASS | HUNG | PASS | **PASS** | 1 | 198 | n=8 blocked + impossible n=4 verified |
| `PY_DAG_SCHED` | py | PASS | HUNG | FAIL | **PASS** | 1 | 400 | disconnected DAG + hidden cycle + solo verif |
| `MATH_EMI_LAW` | math | PASS | PASS | PASS | **PASS** | 1 | 194 | exact EMI + interest + m1p verified |
| `MATH_ODE_RK4` | math | PASS | HUNG | PASS | **PASS** | 1 | 265 | 2/2 analytical RK4 benchmarks verified (<1e- |
| `CPP_GRID_BFS` | cpp | FAIL | HUNG | PASS | **PASS** | 2 | 2012 | Valid grid path (dist=8) | Returned -1 clean |
| `CPP_EXPR_EVAL` | cpp | FAIL | HUNG | FAIL | **FAIL** | 3 | 3668 | g++ error: /tmp/tmpyoxtirg4/main.cpp: In fun |
| `SQL_TOP2_TIES` | sql | FAIL | PASS | FAIL | **PASS** | 2 | 1024 | SQLite3 top-2 verified (5 rows) |
| `SQL_RUN_BAL` | sql | PASS | PASS | PASS | **PASS** | 1 | 58 | SQLite3 running balance verified (6 rows) |
| `JSON_DAG_CP` | json | FAIL | PASS | PASS | **PASS** | 2 | 765 | Valid DAG JSON (critical_path=18) |
| `JSON_PORTFOLIO` | json | FAIL | HUNG | FAIL | **FAIL** | 3 | 2763 | weighted_return_pct=7.65 != exact 7.58 |
