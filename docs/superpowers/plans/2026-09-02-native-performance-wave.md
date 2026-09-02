# Native All-Query Performance Wave Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove the common residency, grouped-aggregation, join-index, and VARCHAR movement overheads that prevent all 43 ClickBench 1M and all 22 TPC-H SF1 queries from reaching the strict 2x gate against DuckDB and the pinned master-era Python baseline.

**Architecture:** Keep DuckDB as the SQL frontend and retain one childless `PhysicalTqexExecution`. Add reusable ATen-native fast paths below the immutable `NativePlan`: connection-owned resident column pages, batched grouped updates, build-unique join indexes, and code-only authoritative VARCHAR consumption. Each fast path is structural, preserves the generic path, and is promoted only by an equal-result A/B benchmark.

**Tech Stack:** C++20/C++23, LibTorch 2.11, ATen CUDA/CPU, DuckDB 1.3 extension APIs, Python 3.11+ benchmark and contract tests.

**Spec:** `docs/superpowers/specs/2026-08-30-sql-native-dual-workload-engine-design.md`

## Global Constraints

- SQL remains the only production query input; no hand-written production query pipelines.
- Every required-native query is childless and reports zero DuckDB fallback.
- Pure GPU and hybrid are measured separately on ClickBench 1M and TPC-H SF1.
- Every timed engine uses no more than 8 CPU cores and every DuckDB connection uses at most 6GB.
- Native hot paths use LibTorch/ATen tensor operations; C++ loops may dispatch columns/specifications but never rows.
- Resident caches share the existing 4 GiB cache cap, 6 GiB live cap, and 2 GiB headroom policy.
- A fast path remains opt-in until exact CPU/CUDA parity and an alternating warm A/B show improvement.

---

### Task 1: Pin and Correct the Performance Baselines

**Files:**
- Modify: `test_workloads/TPCH/benchmark_native_vs_python.py`
- Create: `test_workloads/TPCH/legacy_master_worker.py`
- Test: `test_workloads/TPCH/test_benchmark_native_vs_python.py`

**Interfaces:**
- Consumes: `origin/main` commit SHA, canonical ClickBench/TPC-H SQL, source-bound database identities.
- Produces: `LegacyMasterWorker(command: Sequence[str], cwd: Path)` and JSON-lines requests containing `qid`, `sql`, `warmups`, and `runs`; responses contain schema, normalized rows, samples, status, error, and pinned SHA.

- [ ] **Step 1: Add failing baseline-contract tests**

  Assert that a legacy-only schema-label mismatch is accepted while value and tie-window mismatches still fail. Assert that acceptance rejects a legacy report whose recorded SHA differs from the requested `origin/main` SHA.

- [ ] **Step 2: Run the focused tests and verify failure**

  Run: `.venv/bin/python -m pytest -q test_workloads/TPCH/test_benchmark_native_vs_python.py`

  Expected: the new pinned-SHA and worker-protocol assertions fail before implementation.

- [ ] **Step 3: Implement the persistent pinned worker**

  The parent process starts one worker from a detached `origin/main` worktree, preloads the master table buffer once, and exchanges one JSON object per line. Timed samples include master planning and execution but exclude one-time table residency construction, matching the native and DuckDB warm-residency contract. Unsupported master queries return `UNSUPPORTED` and never substitute DuckDB.

- [ ] **Step 4: Verify the baseline contract**

  Run the focused test command from Step 2 and require every test to pass.

- [ ] **Step 5: Commit the baseline work**

  Commit subject: `Pin master-era performance baselines`.

### Task 2: Add Connection-Owned Resident Column Pages

**Files:**
- Modify: `duckdb_extension/src/tqex/physical_tqex_execution.cpp`
- Modify: `duckdb_extension/src/include/tqex/client_context_state.hpp`
- Modify: `duckdb_extension/src/tqex/client_context_state.cpp`
- Test: `test_workloads/TPCH/test_duckdb_whole_query_execution.py`

**Interfaces:**
- Consumes: immutable read-only table snapshot, physical column id/type, device index, and 2M-row page ordinal.
- Produces: `ResidentColumnPageKey`, connection-owned `ResidentColumnPage`, and `FindOrBuildResidentColumnPages(...)` returning resident batch views plus ledger reservations.

- [ ] **Step 1: Add failing cold-build/warm-hit tests**

  Run the same simple ungrouped, grouped, filtered, and ordered SQL twice on a read-only 1M table. Require the second pure-GPU execution to report zero scan/append time, a resident-page hit, exact oracle rows, no child, and zero fallback.

- [ ] **Step 2: Verify the new tests fail on the Q6-only cache**

  Run: `TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:0 .venv/bin/python -m pytest -q test_workloads/TPCH/test_duckdb_whole_query_execution.py -k resident_column_page`

- [ ] **Step 3: Implement page identity, admission, and reuse**

  Key pages by connection snapshot, table identity, physical column id/type, page ordinal, and device. Build atomically from pristine scan chunks, commit the shared-ledger reservation only after all tensors exist, and publish no partial entry. Reuse resident batch views without H2D copies and reset query-local selection before each consumer.

- [ ] **Step 4: Run focused CPU/CUDA correctness and cache telemetry tests**

  Run the command from Step 2 and the CPU form without `TQEX_TEST_DUCKDB_NATIVE_DEVICE`.

- [ ] **Step 5: Benchmark representative simple scans**

  Alternate cache-disabled and warm-page executions for ClickBench Q2-Q7 and require identical results, zero warm scan/append, and lower median in both native modes.

- [ ] **Step 6: Commit the resident-page work**

  Commit subject: `Reuse immutable resident column pages`.

### Task 3: Batch Compatible Grouped Aggregate Updates

**Files:**
- Modify: `native/include/tqex_grouped_aggregate_c_api.h`
- Modify: `native/src/tqex_grouped_aggregate_c_api.cpp`
- Modify: `duckdb_extension/src/include/tqex/native_aggregate_backend.hpp`
- Modify: `duckdb_extension/src/tqex/native_aggregate_backend.cpp`
- Modify: `duckdb_extension/src/tqex/physical_tqex_execution.cpp`
- Test: `test_workloads/TPCH/test_libtorch_grouped_aggregate_c_api.py`
- Test: `test_workloads/TPCH/test_duckdb_whole_query_execution.py`

**Interfaces:**
- Produces: ABI v11 `tqex_grouped_update_input { int32_t input_index; int32_t data_slot; }` and `tqex_grouped_aggregate_state_update_many_batch(...)`.
- Consumes: one resident batch, one dense group-id slot, and descriptors for COUNT/SUM/AVG specifications.

- [ ] **Step 1: Add failing exactness tests for the v11 call**

  Compare one multi-update with repeated v10 updates across INT32, INT64, FLOAT64, nulls, selection, group nulls, signed INT128 carry, and multiple morsels. Require fail-before-mutation for malformed descriptors.

- [ ] **Step 2: Implement shared validation and tensor reductions**

  Build selection/group validity once. Stack compatible input lanes, scatter counts and floating sums in two dimensions, and preserve the four-limb INT128 representation for integer SUM/AVG. COUNT_DISTINCT/MIN/MAX stay on their existing calls.

- [ ] **Step 3: Run focused CPU and real-CUDA parity**

  Run: `.venv/bin/python -m pytest -q test_workloads/TPCH/test_libtorch_grouped_aggregate_c_api.py`, then rerun with real CUDA access.

- [ ] **Step 4: Integrate one call per grouped morsel**

  Add the backend wrapper and have `NativeGroupedScanMorsel::Flush` build descriptors once per plan, invoke the many-update call once, and route excluded specifications through existing calls.

- [ ] **Step 5: Benchmark broad grouped representatives**

  Alternate old/new prepared executions for TPC-H Q1/Q12 and ClickBench Q10/Q31/Q33. Require exact results and lower GPU/hybrid medians before automatic selection.

- [ ] **Step 6: Commit the grouped-update work**

  Commit subject: `Batch compatible grouped aggregate updates`.

### Task 4: Use Build-Unique Join Indexes

**Files:**
- Modify: `native/include/tqex_hash_join_c_api.h`
- Modify: `native/src/tqex_hash_join_c_api.cpp`
- Modify: `duckdb_extension/src/include/tqex/native_stage_graph.hpp`
- Modify: `duckdb_extension/src/tqex/native_stage_graph.cpp`
- Modify: `duckdb_extension/src/tqex/native_plan.cpp`
- Modify: `duckdb_extension/src/tqex/physical_tqex_execution.cpp`
- Test: `test_workloads/TPCH/test_libtorch_hash_join_c_api.py`
- Test: `test_workloads/TPCH/test_duckdb_whole_query_execution.py`

**Interfaces:**
- Produces: ABI v9 build-unique constructor and `NativeJoinKeyLayout::{GENERIC_HASH, UNIQUE_SORTED, DENSE_UNIQUE}`.
- Consumes: schema-proven single-column INT32/INT64 PRIMARY KEY or UNIQUE+NOT NULL provenance.

- [ ] **Step 1: Add failing dense/sorted unique-index tests**

  Cover INNER/LEFT/SEMI/ANTI, null probes, selection, payload projection, dense-range cap equality, sorted fallback, and duplicate build-key failure before publication.

- [ ] **Step 2: Implement ATen dense and sorted indexes**

  Dense mode uses `full` plus `index_copy_`; sorted mode stores one key order and probes with `searchsorted` plus exact equality. Both produce at most one build row per probe and reuse existing projection code.

- [ ] **Step 3: Prove uniqueness in lowering**

  Propagate base-column provenance through direct projections and filters. Select a unique layout only for a catalog PRIMARY KEY or UNIQUE+NOT NULL build key; every other join remains generic.

- [ ] **Step 4: Run focused CPU/CUDA and TPC-H correctness tests**

  Run the hash-join C API tests and required-native TPC-H SF1 Q4/Q10/Q19/Q20/Q21 in both modes with zero fallback.

- [ ] **Step 5: Benchmark representative joins**

  Alternate generic and unique-index execution for the same prepared plans. Require identical output and a lower median before automatic layout selection.

- [ ] **Step 6: Commit the unique-index work**

  Commit subject: `Index schema-proven unique join keys`.

### Task 5: Keep Authoritative VARCHAR Codes Resident

**Files:**
- Modify: `native/include/tqex_string_dictionary_c_api.h`
- Modify: `native/src/tqex_string_dictionary_c_api.cpp`
- Modify: `duckdb_extension/src/tqex/physical_tqex_execution.cpp`
- Modify: `duckdb_extension/src/tqex/native_plan.cpp`
- Test: `test_workloads/TPCH/test_libtorch_string_dictionary_c_api.py`
- Test: `test_workloads/TPCH/test_duckdb_whole_query_execution.py`

**Interfaces:**
- Produces: trusted contiguous-ROWID narrow/view attachment and structural `requires_raw_varchar` plan metadata.
- Consumes: snapshot-owned authoritative row codes/validity plus projected ROWIDs.

- [ ] **Step 1: Add failing code-only warm-hit tests**

  Require full contiguous ROWIDs to use a view, reordered/subset ROWIDs to use tensor `index_select`, and byte-consuming predicates/final representatives to retain exact raw payload.

- [ ] **Step 2: Implement direct code attachment**

  Attach `row_codes.narrow(...)` and validity views without copy for contiguous ranges. Use `index_select` for arbitrary ROWIDs. Skip raw VARCHAR upload only when every consumer is dictionary-code-only.

- [ ] **Step 3: Run Q6/Q26/Q34/Q35 correctness and A/B benchmarks**

  Require DuckDB-equal rows, childless execution, zero fallback, lower H2D bytes, and lower GPU/hybrid warm medians.

- [ ] **Step 4: Commit the code-only work**

  Commit subject: `Keep authoritative VARCHAR codes resident`.

### Task 6: Re-run the Complete Acceptance Matrix

**Files:**
- Create: `docs/benchmarks/2026-09-02-all-query-native-performance.json`
- Modify: `docs/benchmarks.md`

**Interfaces:**
- Consumes: the pinned master worker, DuckDB CPU runner, native GPU/hybrid runners, and canonical workload databases.
- Produces: four machine-readable 2x acceptance reports and one consolidated gate artifact.

- [ ] **Step 1: Run native boundary verification**

  Run `make -C native test`, the C++23 canary, SQL/bridge tests, and real-CUDA focused operator tests.

- [ ] **Step 2: Run full correctness**

  Require TPC-H SF1 22/22 and ClickBench 1M 43/43 in both modes, all childless with zero fallback.

- [ ] **Step 3: Run four symmetric performance reports**

  Use two warmups and at least three timed runs per query for ClickBench/TPC-H and GPU/hybrid. Record medians, p95, commit SHAs, versions, device, 8-core/6GB limits, cache state, and result validation.

- [ ] **Step 4: Evaluate the strict gate without averaging**

  A query passes only when both `legacy_ms / native_ms >= 2.0` and `duckdb_ms / native_ms >= 2.0` in each native mode. Unsupported/mismatched baselines remain explicit and cannot be hidden by a geometric mean.

- [ ] **Step 5: Commit and push the verified wave**

  Commit subject: `Record all-query native performance gate`; push only verified commits authored by TenzzaLab.
