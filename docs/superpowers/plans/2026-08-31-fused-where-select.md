# Fused WHERE and SELECT Expression Implementation Plan

> **For agentic workers:** Implement this plan task-by-task in the isolated worktree. The configured `subagent-driven-development` and `executing-plans` skills are disabled, so execution remains inline in the current Codex session.

**Goal:** Fuse supported fixed-width SQL predicates and scalar projections into one cached LibTorch C++ backend program per prepared native plan.

**Architecture:** Reuse the existing filter clauses and expression bytecode as preparation inputs for a new combined C API. Execute one parallel scalar loop in the first CPU provider, retain the existing separate ATen programs on every device, and select providers through a connection-local `off|auto|required` policy. Accelerator fusion remains behind a device-neutral AOTInductor/provider interface.

**Tech Stack:** C++17, LibTorch/ATen, DuckDB extension APIs, Python `unittest`/`ctypes`.

**Spec:** `docs/superpowers/specs/2026-08-31-fused-where-select-design.md`

## Global Constraints

- Add no Python or system package dependency.
- Preserve DuckDB 1.3.0 and Torch 2.11.0 ABI expectations in the current snapshot.
- Preserve whole-query engine ownership and required-native zero-fallback behavior.
- Keep CPU execution functional without CUDA availability.
- Keep CUDA, ROCm, and future accelerator details outside the core fused-program ABI.
- Do not modify or merge the temporary snapshot commit into the primary worktree.

---

### Task 1: Lock Fused C API Semantics

**Files:**
- Create: `native/include/tqex_fused_expression_c_api.h`
- Create: `test_workloads/TPCH/test_libtorch_fused_expression_c_api.py`

**Interfaces:**
- Consumes: existing `tqex_filter_clause`, `tqex_expression_instruction`, `tqex_expression_output_spec`, and `tqex_batch_state` definitions.
- Produces: opaque `tqex_fused_expression_program`, create/evaluate/destroy functions, version `1`.

- [x] Define the combined program creation arguments, batch evaluation slot mappings, documented ownership, and error contract.
- [x] Add a failing CPU test for `(a > 10 AND b IS NOT NULL)` plus outputs `a * 2` and `CASE WHEN b > 0 THEN b ELSE 0 END`.
- [x] Add null, initial-selection, integer divide-by-zero, malformed-program, and capacity tests.
- [x] Run `.venv/bin/python -m unittest -v test_workloads.TPCH.test_libtorch_fused_expression_c_api` and confirm failure because the symbols do not exist.

### Task 2: Implement the CPU Fused Evaluator

**Files:**
- Create: `native/src/tqex_fused_expression_c_api.cpp`
- Modify: `native/CMakeLists.txt`
- Modify: `native/Makefile`

**Interfaces:**
- Consumes: Task 1 C API and resident `TqexBatchColumn` storage.
- Produces: validated copied program state and `tqex_fused_expression_program_evaluate_batch`.

- [x] Copy filter literals and expression metadata into owned immutable program storage.
- [x] Validate topological filter indices, postfix stack depth, scalar types, slot capacities, and configured program caps.
- [x] Implement typed scalar load/store helpers and SQL value-validity pairs.
- [x] Implement one `at::parallel_for` row loop for filter clauses and projection slices.
- [x] Append projection outputs to the resident batch and intersect its existing selection.
- [x] Run the Task 1 test until all CPU cases pass.
- [x] Run the existing filter and expression C API tests to prove behavior remains locked.

### Task 3: Add Device-neutral Provider Selection

**Files:**
- Modify: `duckdb_extension/src/include/tqex_execution_mode.hpp`
- Modify: `duckdb_extension/src/tqex_execution_mode.cpp`
- Modify: `tqex/connection.py`
- Modify: `tqex/cli.py`
- Test: `test_workloads/TPCH/test_duckdb_execution_modes.py`

**Interfaces:**
- Consumes: validated immutable fused program from Task 2 and connection-local DuckDB configuration.
- Produces: `off|auto|required` fusion policy and a provider decision independent of CUDA/ROCm details.

- [x] Add a connection-local fusion policy with canonical values `off`, `auto`, and `required`.
- [x] Keep the existing separate filter/expression programs constructed for all policies.
- [x] Select the CPU fused provider only when the program validates and the backend device is CPU.
- [x] In `auto`, use the existing ATen path when no provider supports the active device.
- [x] In `required`, return a stable prepare-time support error when no provider is available.
- [x] Add policy parsing, connection isolation, and invalid-value tests.
- [x] Document the future AOTInductor provider cache key without adding CUDA-only code.

### Task 4: Wire Fused Programs into NativePlan

**Files:**
- Modify: `duckdb_extension/src/include/tqex/native_aggregate_backend.hpp`
- Modify: `duckdb_extension/src/tqex/native_aggregate_backend.cpp`
- Modify: `duckdb_extension/src/include/tqex/native_plan.hpp`
- Modify: `duckdb_extension/src/tqex/native_plan.cpp`
- Modify: `duckdb_extension/src/tqex/physical_tqex_execution.cpp`

**Interfaces:**
- Consumes: fused C API symbols and the existing prepared filter/expression metadata.
- Produces: `NativeFusedExpressionProgram`, backend create/apply methods, `NativePlan::fused_expression_program`, and one shared morsel helper.

- [x] Load and version-check the new symbols with the native backend.
- [x] Build the fused program after existing programs during `PrepareTqexPlan`; retain separate programs when fusion reports unsupported semantics.
- [x] Extract the repeated filter/string-filter/expression sequence into one helper.
- [x] Call the fused program when present; otherwise execute the existing sequence unchanged.
- [x] Replace all filtered, ordered, grouped, cached, and join morsel call sites with the helper where their slot contracts match.
- [x] Build both native and DuckDB extension targets.

### Task 5: Prove SQL Integration and Record the Handoff

**Files:**
- Modify: `test_workloads/TPCH/test_duckdb_native_aggregate_plan.py`
- Modify: `docs/architecture.md`
- Create: `docs/implementation-notes/2026-08-31-fused-where-select.md`

**Interfaces:**
- Consumes: prepared-plan fused execution from Task 4.
- Produces: regression evidence and a concise explanation for the concurrent DuckDB session.

- [x] Add SQL cases combining numeric WHERE predicates, projection arithmetic, nulls, and aggregate consumption.
- [x] Assert results match DuckDB in CPU required-native mode with zero fallback.
- [x] Run `make -C native test` and the focused DuckDB execution suites.
- [x] Record that CUDA and ROCm continue through the unfused ATen provider until portable AOT providers are implemented.
- [x] Document architecture, supported fusion boundaries, cache lifetime, verification commands, and remaining CUDA risk.
- [x] Commit only the feature changes on top of the temporary snapshot using Lore trailers.
- [x] Generate the child-commit patch and apply it to the primary worktree without merging the snapshot commit.

### Task 6: Promote a Performance-qualified Producer-consumer Fusion

**Files:**
- Modify: `native/include/tqex_linear_aggregate_c_api.h`
- Modify: `native/src/tqex_linear_aggregate_c_api.cpp`
- Modify: `duckdb_extension/src/tqex/native_plan.cpp`
- Modify: `duckdb_extension/src/tqex/physical_tqex_execution.cpp`
- Test: `test_workloads/TPCH/test_libtorch_linear_aggregate_c_api.py`
- Test: `test_workloads/TPCH/test_duckdb_native_aggregate_plan.py`

- [x] Extend linear aggregate lowering through one affine input projection and pushed scan filter.
- [x] Add a CPU filtered-linear state that compares and reduces without selection/projection tensors.
- [x] Preserve the unfused path under `off` and the generic experimental provider under `required`.
- [x] Alternate prepared `off` and `auto` executions across two 20-sample runs.
- [x] Auto-enable only the filtered-linear shape after proving a 2.399x median speedup.
- [x] Apply the performance-qualified child change to the shared `dev/duckdb-integration` worktree.
- [x] Commit the integrated shared worktree directly to `dev/duckdb-integration` after the concurrent agent is paused.
