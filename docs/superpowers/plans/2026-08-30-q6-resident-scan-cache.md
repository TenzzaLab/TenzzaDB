# Q6 Resident Scan Cache Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reuse resident base-table scan batches for repeated read-only SQL executions in the Q6 path so warm runs skip rematerializing the same data.

**Architecture:** Add a small cache around the native scan materialization path. The cache stores a fully resident `tqex_batch_state` on the chosen ATen device, resets its selection mask before reuse, and only participates when the underlying DuckDB attachment is read-only and the query is running in auto-commit mode. Keep the cache bounded and fail open if an entry would exceed the memory budget.

**Tech Stack:** C++ DuckDB extension code, LibTorch resident batch C API, Python integration tests.

**Spec:** `test_workloads/TPCH/queries/Q6.py`, `tqex/connection.py`, `test_workloads/TPCH/benchmark_native_vs_python.py`

## Global Constraints

- Max CPU threads for native execution: 8
- Cache only base-table scans on read-only DuckDB databases
- Preserve exact DECIMAL and filter semantics
- Do not introduce DuckDB relational execution inside TQEX
- Do not touch benchmark docs

---

### Task 1: Extend the resident batch C API with selection reset support

**Files:**
- Modify: `native/include/tqex_batch_c_api.h`
- Modify: `native/src/tqex_batch_c_api.cpp`
- Modify: `native/src/tqex_batch_internal.hpp`
- Test: `test_workloads/TPCH/test_libtorch_batch_c_api.py`

**Interfaces:**
- Consumes: `tqex_batch_state::selection`
- Produces: `tqex_batch_reset_selection(tqex_batch_state *)`

- [ ] **Step 1: Write the failing test**

Add a test that filters a batch, resets the selection, and verifies all rows become selected again.

- [ ] **Step 2: Run the focused test to confirm the symbol is missing**

Run: `python -m pytest test_workloads/TPCH/test_libtorch_batch_c_api.py -k selection -v`

- [ ] **Step 3: Implement the minimal C API**

Add a boolean-selection reset helper that restores every row to selected on the batch device.

- [ ] **Step 4: Run the focused test again**

Run: `python -m pytest test_workloads/TPCH/test_libtorch_batch_c_api.py -k selection -v`

### Task 2: Add a bounded resident scan cache for read-only repeated scans

**Files:**
- Modify: `duckdb_extension/src/include/tqex/physical_tqex_execution.hpp`
- Modify: `duckdb_extension/src/tqex/physical_tqex_execution.cpp`
- Modify: `duckdb_extension/src/tqex_optimizer_hook.cpp`
- Modify: `duckdb_extension/src/include/tqex_optimizer_hook.hpp`

**Interfaces:**
- Consumes: scan bind data, connection read-only state, batch reset API
- Produces: a reusable cached resident batch and cache hit/miss counters in hook state

- [ ] **Step 1: Write the failing cache test**

Add a regression test that runs the same Q6 SQL twice on a read-only database and checks the second execution hits the cache.

- [ ] **Step 2: Implement cache lookup and storage**

Create a small per-connection cache keyed by the Q6 base-table scan signature and guarded by read-only/auto-commit checks.

- [ ] **Step 3: Wire the cache into the native scan flush path**

Reuse the cached resident batch when available; otherwise materialize a fresh one and store it if it fits the budget.

- [ ] **Step 4: Verify the cache hit behavior**

Run the new test and confirm one miss followed by one hit.

### Task 3: Add read-only and mutation-safety regression coverage

**Files:**
- Modify: `test_workloads/TPCH/test_duckdb_native_filtered_scan_plan.py`
- Modify: `test_workloads/TPCH/test_duckdb_native_ordered_filtered_scan_plan.py`
- Modify: `test_workloads/TPCH/test_benchmark_native_vs_python.py`

**Interfaces:**
- Consumes: `tqex.connect(read_only=...)`
- Produces: tests that assert caching is disabled outside the read-only path

- [ ] **Step 1: Write a non-read-only regression**

Add a test that opens the database writable and confirms the cache is not reused.

- [ ] **Step 2: Add a benchmark-side read-only assertion**

Check that the benchmark executors continue to pass `read_only=True` to DuckDB and TQEX connections.

- [ ] **Step 3: Run the focused test set**

Run the new cache test and the existing native-plan tests that exercise the Q6 path.
