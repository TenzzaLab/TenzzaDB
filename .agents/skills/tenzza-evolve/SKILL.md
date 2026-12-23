---
name: tenzza-evolve
description: SkySynth 5-role autonomous GPU kernel evolution loop for TenzzaDB. Use when profiling analytical SQL hotspots, synthesizing candidate PhysicalKernelDescriptor variants or TileLang PrimFuncs in isolated git worktrees, red-teaming candidates with the 3-level SQL generator and Zeller ddmin minimizer, verifying candidates exclusively through trusted-base scripts/evolve/verify_candidate.py, and handing off verified candidate branches for human review.
---

# `tenzza-evolve` — SkySynth 5-Role Autonomous Kernel Evolution Skill

This skill orchestrates a bounded, tamper-proof, **5-role autonomous kernel evolution loop** for **TenzzaDB *(formerly TQEX)*** (adapted from the SkySynth multi-role synthesis, red-team, and trusted-evaluator pattern). Every candidate kernel or physical variant is authored strictly against general SQL operator classes, stress-tested by an independent Red-Team Auditor, gated exclusively by the trusted-base verifier, and handed off on a clean candidate branch for **human-in-the-loop review**.

> [!IMPORTANT]
> **Non-Negotiable Safety Locks**
> 1. **Never auto-merge, never `git push`**: The Evolution Coordinator NEVER merges into `main`, `master`, `perf/gpu-sota`, or `feat/nextgen-gpu-architecture`, and NEVER executes `git push` or opens automated PRs.
> 2. **Trusted-Base Evaluator Only**: Always invoke `scripts/evolve/verify_candidate.py` from the trusted `--base-repo` checkout — NEVER execute the candidate worktree's copy of `verify_candidate.py` or `scripts/ci/*`.
> 3. **Bounded Generations (`max_generations <= 3`)**: Terminate after at most **3 generations** (`gen 1..3`) or earlier once a winning candidate clears all 4 gates.
> 4. **Zero Benchmark Specialization**: Candidates MUST target general SQL operator classes (`SCAN_FILTER`, `EXPR_EVAL`, `STRING_OP`, `GROUPED_AGG`, `UNGROUPED_AGG`, `HASH_JOIN`, `SORT_TOPN`, `WINDOW`, `SET_OP`, `LIMIT_OFFSET`), encodings, and cost features — NEVER dataset names, table/column names, query IDs, or hardcoded benchmark literals.
> 5. **Strict Attribution**: Any candidate commit uses `Hao Zhang <zhanghaowuda12@gmail.com>` with `Tested:` / `Scope-risk:` Lore trailers and `Co-authored-by: TenzzaLab <299780388+TenzzaLab@users.noreply.github.com>`, with **zero** AI trailers.

---

## Architecture: The 5 SkySynth Roles

```mermaid
flowchart TD
    P["1. Profiler<br/>scripts/evolve/profile_workload.py"]
    S["2. Synthesizer-1..K<br/>Isolated Worktrees + KernelRegistry / TileLang / HIP"]
    R["3. Red-Team Auditor<br/>3-Level SQLGen + ddmin -> regressions/"]
    E["4. Evaluator (Trusted Base Only)<br/>scripts/evolve/verify_candidate.py"]
    C["5. Evolution Coordinator<br/>max_generations <= 3, Auto-Cleanup, Human Handoff"]

    P -->|"Sanitized JSON Hotspot Dossier"| S
    S -->|"K Candidate Worktrees"| R
    R -->|"Additive Counterexamples in regressions/"| E
    S -->|"Candidate Branches"| E
    E -->|"JSON Gate Report (Exit 0 / 1 / 2)"| C
    C -->|"Gen < 3 & Red-Team/Gate Feedback"| S
    C -->|"Rejected: --cleanup-rejected"| CLEAN["Remove Worktree & Delete Branch"]
    C -->|"Accepted: All 4 Gates PASS"| HANDOFF["Human-in-the-Loop Branch Handoff"]
```

### Role 1 — `Profiler`
- **Responsibility**: Identify the highest-impact `(logical_op_class, physical_variant, operator_family, fallback_reason)` bottleneck or variant gap without leaking dataset schemas, table names, or column names into candidate briefs.
- **Command**:
  ```bash
  BASE_REPO="$(git rev-parse --show-toplevel)"
  EVOLVE_ID="${EVOLVE_ID:-$(date +%Y%m%d-%H%M%S)}"
  OUT_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/tenzza/evolve/${EVOLVE_ID}"
  mkdir -p "$OUT_DIR"

  "$BASE_REPO/.venv/bin/python" "$BASE_REPO/scripts/evolve/profile_workload.py" \
    --workload-spec "$WORKLOAD_SPEC" \
    --database "$DB_PATH" \
    --mode auto \
    --device cuda:0 \
    --read-only \
    --cpu-threads 4 \
    --output-json "$OUT_DIR/hotspot_dossier.json"
  ```
  *(For a self-contained rehearsal without an external database, replace `--workload-spec` + `--database` with `--synthetic --synthetic-rows 32768 --disable-execution-cache`.)*
- **Output Artifact**: `$OUT_DIR/hotspot_dossier.json` containing:
  - `top_hotspot`: `{logical_op_class, current_physical_variant, current_operator_family, fallback_reason, gap_kind, latency_share_pct, total_ms}`
  - `hotspots[]`: ranked latency distributions (`p50_ms`, `p95_ms`, `share_pct`, `storage_backends`, `io_transports`, `col_layouts`, `rg_pruned_total`, `rg_scan_fallback_total`) using anonymized `stmt_<sha256[:12]>` hashes only.

### Role 2 — `Synthesizer-1..K` (Parallel Isolated Candidates)
- **Responsibility**: Given ONLY `$OUT_DIR/hotspot_dossier.json` (plus any minimized counterexamples from prior generations), spawn `K` (`1 <= K <= 3`) independent candidate implementations exploring distinct algorithmic strategies (e.g., compressed direct kernel, TileLang AOT PrimFunc, SMEM/L2 radix-partitioned variant, or cost-model refinement).
- **Mandatory Portable Worktree Isolation**:
  ```bash
  WT_ROOT="${XDG_CACHE_HOME:-$HOME/.cache}/tenzza/worktrees"
  mkdir -p "$WT_ROOT"
  for k in $(seq 1 "$K"); do
    CAND_BRANCH="work/evolve-${EVOLVE_ID}-cand-${k}"
    CAND_WT="${WT_ROOT}/evolve-${EVOLVE_ID}-cand-${k}"
    git -C "$BASE_REPO" worktree add -b "$CAND_BRANCH" "$CAND_WT" HEAD
    ln -sfn "$BASE_REPO/.venv" "$CAND_WT/.venv"
    ln -sfn "$BASE_REPO/third_party" "$CAND_WT/third_party"
  done
  ```
- **Hard Implementation Rules (Every Candidate)**:
  1. Register new variants declaratively in `KernelRegistry` (`duckdb_extension/src/runtime/kernel_registry.{hpp,cpp}` or modular runtime registration) under one of the 10 bounded `LogicalOpClass`es with an accurate `is_eligible` predicate and `estimate_cost_us` model so `KernelSelector` selects the variant **naturally when `TQEX_FORCE_PHYSICAL_VARIANT` is UNSET**.
  2. Author GPU kernels as either:
     - **Declarative TileLang PrimFunc** in `native/tilelang/tcr_fused_ops.py` followed by `.venv/bin/python native/tilelang/generate_kernels.py` (regenerating byte-exact CUDA `.cu`, ROCm `.hip`, and `.hpp`), OR
     - **Portable HIP/CUDA kernel** in `engine/runtime/`, `engine/string/`, `engine/expr/`, or `engine/ops/` linked into `libtenzza_engine.so` (**zero external tensor runtime dependencies**, using `hip*` APIs via `engine/runtime/gpu_compat.hpp`, wave32/wave64 safe, zero spin-locks, zero raw `cuda*` calls, `.hpp` for device headers).
  3. Keep `duckdb_extension/src/` strict `-std=c++11`, `native/` C++20 and `make -C native canary-cxx23` **0 warnings**, pure C headers in `native/include/`, and `<= 2,500` LOC per file.
  4. **Protected-Path Policy — NEVER touch**:
     - `scripts/ci/*`
     - `scripts/evolve/*`
     - `third_party/duckdb/*`
     - Any existing file under `test/`, `verification/`, `test_workloads/`, or `duckdb_extension/test/`!
  5. Sync `docs/operator-support-matrix.md` whenever a new public C ABI symbol or `operator_family` is introduced.

### Role 3 — `Red-Team Auditor` (Adversarial Falsification & Co-Evolving Regression Corpus)
- **Responsibility**: Actively try to break every candidate BEFORE final acceptance! Never trust the Synthesizer's own tests.
- **Adversarial Attack Checklist**:
  1. **Forced-Variant Level-1 Matrix**: Run `verification/variant_oracle_matrix/harness.py` with `TQEX_FORCE_PHYSICAL_VARIANT=<variant_id>` across all 7 DuckDB encodings (`CONSTANT`, `RLE`, `BITPACKING`, `LOCAL_DICT`, `FSST`, `UNCOMPRESSED_FIXED`, `UNCOMPRESSED_VARCHAR`), local Parquet, real Vortex `VTXF`, and adversarial boundary inputs:
     - `NULL` vs `""` (empty string)
     - `NaN` (`NaN == NaN` in grouping/join/set-op, `NaN > +Inf` in sort), `-0.0 == +0.0`, `-Inf` / `+Inf`
     - `INT64_MIN` / `INT64_MAX`, 128-bit `SUM` / `DECIMAL(38,s)` overflow
     - Non-binary collations (`COLLATE NOCASE` -> must fail closed cleanly!)
     - Heavy duplicate chains (`> 64` identical join keys), Zipf 90% skew, empty & 1-row tables
     - Tight VRAM (`TQEX_GPU_STORE_BUDGET_BYTES=268435456`, i.e. 256 MiB eviction stress)
  2. **Level-2 Boundary Wrappers & Level-3 Fuzzer + TLP**:
     - Run `verification/sql_generator/subplan_equiv.py` (CTE, Window, `UNION ALL`, `INTERSECT`, outer `HAVING`) and `verification/sql_generator/plan_fuzzer.py` (randomized neutral schemas, renamed tables/columns, scoped SQLancer TLP, `Cold == Hot == 256MB-Evicted == parallel=4`).
  3. **Zeller `ddmin` Counterexample Minimization & Additive Regression Capture**:
     - Whenever any mismatch, crash, or edge-case bug is found, invoke `verification/sql_generator/minimizer.py` (`minimize_failing_case`) to shrink the failing table and SQL AST to a 1-minimal `repro_<seed>.sql`.
     - Save the minimized reproduction as an **additive-only** file under:
       ```text
       verification/variant_oracle_matrix/regressions/repro_<evolve_id>_<seed>.sql
       ```
     - Pass the minimized `repro_*.sql` back to the Synthesizer for the next repair generation (`gen + 1 <= 3`) AND keep the additive regression file in the candidate worktree so `verify_candidate.py` replays it permanently across all subsequent evaluations!

### Role 4 — `Evaluator` (Trusted-Base 4-Gate Verifier)
- **Responsibility**: Run the trusted-base verifier from `$BASE_REPO` ONLY — never from `$CAND_WT`!
- **Command**:
  ```bash
  "$BASE_REPO/.venv/bin/python" "$BASE_REPO/scripts/evolve/verify_candidate.py" \
    --base-repo "$BASE_REPO" \
    --candidate-worktree "$CAND_WT" \
    --variant-id "$CAND_VARIANT_ID" \
    --workload-spec "$WORKLOAD_SPEC" \
    --min-speedup 1.05 \
    --max-regression-pct 5.0 \
    --cleanup-rejected \
    --output-json "$OUT_DIR/eval_gen${GEN}_cand${k}.json"
  ```
- **Enforced Fail-Closed Contract**:
  - **Pre-Check (Exit `2`)**: Verifies `--base-repo` & `--candidate-worktree` are distinct valid git worktrees, confirms the verifier binary matches `--base-repo/scripts/evolve/verify_candidate.py` (refusing execution from `--candidate-worktree`), and requires live GPU (`--require-gpu` default) AND live `tilelang` (`--require-tilelang` default). Missing GPU or `tilelang` exits **`2`** — NEVER `0`.
  - **Protected-Path Diff Policy (Exit `1`)**: Rejects any change to `scripts/ci/*`, `scripts/evolve/*`, `third_party/duckdb/*`, or modification/deletion of any existing test file under `test/`, `verification/`, `test_workloads/`, `duckdb_extension/test/`; permits **additive-only** new files under `verification/variant_oracle_matrix/regressions/`.
  - **Gate 1 — Build, `canary-cxx23`, Lint & Docs**: Runs trusted `check_anti_hack.py`, `check_rocm_portability.py`, `check_tilelang_codegen.py --verify-codegen`, `make -C native build`, `make -C native canary-cxx23` (0 warnings), `make -C duckdb_extension build`, and unmodified `test/test_documentation.py`.
  - **Gate 2 — Forced-Variant Level-1 Oracle Parity**: Runs with `TQEX_FORCE_PHYSICAL_VARIANT=<variant_id>` against DuckDB 1.3.0 (`threads=4`) + replays all regressions under `verification/variant_oracle_matrix/regressions/`.
  - **Gate 3 — Unseen 3-Level SQL Generator + Table/Column Rename Invariance (`TQEX_FORCE_PHYSICAL_VARIANT` UNSET!)**: Explicitly strips `TQEX_FORCE_PHYSICAL_VARIANT` from env, executes unseen randomized & renamed-schema queries + co-evolving regressions, and asserts **0 mismatches** AND **`candidate_hit_count > 0`**.
  - **Gate 4 — Hardware Speedup & Zero-Regression (`TQEX_FORCE_PHYSICAL_VARIANT` UNSET!)**: Explicitly strips `TQEX_FORCE_PHYSICAL_VARIANT` from env, benchmarks candidate vs baseline on unseen renamed tables, and asserts **`candidate_hit_count > 0`**, `speedup >= --min-speedup`, `max_regression_pct <= --max-regression-pct`, and 0 oracle mismatches.

### Role 5 — `Evolution Coordinator`
- **Responsibility**: Drive up to **`max_generations = 3`** rounds, prune failing candidates, and hand off the winning candidate branch to a human reviewer.
- **Decision Loop**:
  1. **Generation 1..3** (`GEN <= 3`):
     - Collect Evaluator exit codes & JSON reports for candidates `1..K`.
     - If ANY candidate exits **`2`** (`GPU_UNAVAILABLE` / `TILELANG_UNAVAILABLE` / `TRUSTED_BASE_VIOLATION`), **STOP immediately** and report the environment block to the user (do not retry blindly or bypass).
     - Any candidate exiting **`1`** is rejected and automatically cleaned up via `--cleanup-rejected` (`git worktree remove --force` + `git branch -D`, refusing protected branches). Feed Red-Team counterexamples (`verification/variant_oracle_matrix/regressions/repro_*.sql`) and Gate diagnostics into the next generation (`GEN + 1`) if `GEN < 3` and no winner exists yet.
     - Among all candidates exiting **`0`**, select the highest verified `gate4.speedup` with `0` regressions and clean diff. Clean up non-winning candidate worktrees/branches.
  2. **Human-in-the-Loop Candidate Branch Handoff** (when a winner exists):
     - Commit the winning diff + any co-evolving additive regressions in the winning worktree with Lore trailers (`Tested:`, `Scope-risk:`, `Author: Hao Zhang <zhanghaowuda12@gmail.com>`, `Co-authored-by: TenzzaLab <299780388+TenzzaLab@users.noreply.github.com>`, **0 AI trailers**).
     - Present a concise handoff summary to the user:
       - Winning branch name (`work/evolve-<id>-cand-<k>`) & worktree path
       - Hotspot dossier (`top_hotspot` before -> `gate4.speedup` after, `candidate_hit_count`)
       - Additive Red-Team regressions captured under `verification/variant_oracle_matrix/regressions/`
       - Full Gate 1–4 JSON artifact paths
     - **STOP** and wait for human approval before any local merge. Never run `git push`.

---

## Bounded Quick-Start Rehearsal (End-to-End Verification)

An independent actor reading ONLY this file can execute a complete, bounded 1-generation rehearsal on a local GPU host in under 2 minutes:

```bash
set -euo pipefail
BASE_REPO="$(git rev-parse --show-toplevel)"
EVOLVE_ID="rehearsal-$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/tenzza/evolve/${EVOLVE_ID}"
WT_ROOT="${XDG_CACHE_HOME:-$HOME/.cache}/tenzza/worktrees"
mkdir -p "$OUT_DIR" "$WT_ROOT"

# Step 1 (Profiler): Profile built-in synthetic multi-operator workload
"$BASE_REPO/.venv/bin/python" "$BASE_REPO/scripts/evolve/profile_workload.py" \
  --synthetic \
  --synthetic-rows 65536 \
  --mode tqex-gpu \
  --device cuda:0 \
  --cpu-threads 4 \
  --disable-execution-cache \
  --output-json "$OUT_DIR/hotspot_dossier.json"

# Step 2 (Synthesizer-1): Create isolated portable candidate worktree
CAND_BRANCH="work/evolve-${EVOLVE_ID}-cand-1"
CAND_WT="${WT_ROOT}/evolve-${EVOLVE_ID}-cand-1"
git -C "$BASE_REPO" worktree add -b "$CAND_BRANCH" "$CAND_WT" HEAD
ln -sfn "$BASE_REPO/.venv" "$CAND_WT/.venv"
ln -sfn "$BASE_REPO/third_party" "$CAND_WT/third_party"

# Step 3 (Red-Team Auditor): Capture an additive regression into regressions/
cat > "$CAND_WT/verification/variant_oracle_matrix/regressions/repro_${EVOLVE_ID}.sql" <<'SQL'
-- Minimized boundary regression (rehearsal)
DROP TABLE IF EXISTS t_repro_rehearsal;
CREATE TABLE t_repro_rehearsal (k_grp INTEGER, v_val BIGINT);
INSERT INTO t_repro_rehearsal VALUES (1, 10), (1, NULL), (2, -5), (NULL, 7);
SELECT k_grp, COUNT(*) AS cnt, SUM(v_val) AS total FROM t_repro_rehearsal GROUP BY k_grp ORDER BY k_grp ASC NULLS LAST;
SQL

# Step 4 (Evaluator — Trusted Base ONLY): Run all 4 gates
# Omit --skip-build for full C++/CUDA + canary-cxx23 rebuild; --baseline-mode duckdb
# verifies live GPU speedup over DuckDB CPU on a 1,048,576-row unseen renamed table.
"$BASE_REPO/.venv/bin/python" "$BASE_REPO/scripts/evolve/verify_candidate.py" \
  --base-repo "$BASE_REPO" \
  --candidate-worktree "$CAND_WT" \
  --variant-id "agg.a1_smem_direct" \
  --baseline-mode duckdb \
  --row-count 1048576 \
  --min-speedup 1.05 \
  --skip-build \
  --cleanup-rejected \
  --output-json "$OUT_DIR/eval_gen1_cand1.json"

# Step 5 (Coordinator cleanup after rehearsal):
git -C "$BASE_REPO" worktree remove --force "$CAND_WT"
git -C "$BASE_REPO" branch -D "$CAND_BRANCH"
```

### Troubleshooting Exit Codes
- **Exit `0`**: Candidate accepted across Pre-Check, Protected-Path Diff Policy, and Gates 1–4.
- **Exit `1`**: Candidate rejected (inspect `reason`, `protected_paths.violations`, `gate1.failed_step`, `gate2.mismatches`, `gate3.fail_reason`, or `gate4.fail_reason` in `--output-json`). When `--cleanup-rejected` is set, the rejected worktree and branch are removed automatically (`cleanup.cleaned_up == true`).
- **Exit `2`**: Environment or trust-boundary block (`GPU_UNAVAILABLE`, `TILELANG_UNAVAILABLE`, `TRUSTED_BASE_VIOLATION`, `INVALID_CANDIDATE_WORKTREE`). Resolve the environment issue and re-run — never weaken or bypass the verifier.
