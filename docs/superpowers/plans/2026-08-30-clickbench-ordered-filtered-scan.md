# ClickBench Ordered Filtered Scan Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a NativePlan-only ordered filtered scan slice for ClickBench Q25-Q27 so the optimizer can recognize the shape and record sort/limit metadata without wiring execution yet.

**Architecture:** DuckDB remains the SQL frontend. The new native plan kind captures an `ORDER_BY` root, a direct identity projection chain, the base `seq_scan`, pushed filters, direct output sources, direct sort-key sources, and optional `LIMIT/OFFSET` metadata. Prepare still declines to wire execution and returns an explicit `EXECUTION_NOT_WIRED` decision until the physical executor lands.

**Tech Stack:** DuckDB 1.3 C++ extension, C++11, existing TQEX NativePlan IR, pytest/unittest.

**Spec:** `docs/superpowers/specs/2026-08-30-clickbench-small-scale-foundation-design.md`

## Global Constraints

- SQL text is the only public query input.
- Engine choice is whole-query exclusive; TQEX plans have no DuckDB physical children.
- `tqex_required=true` turns unsupported native lowering into a prepare-time error.
- `tqex-hybrid` CPU work is native TQEX work, never DuckDB fallback.
- DuckDB version remains exactly 1.3.0; no new runtime dependency is added.
- Current C++/LibTorch/ATen acceptance requires every query to be at least 2x faster than both the master-era Python TQEX adapter and separately timed DuckDB CPU at ClickBench 1M and TPC-H SF1, under identical SQL, data, result-validation, warm-up/run count, hotness, and materialization rules in both TQEX modes. Every run is capped at 8 CPU cores; 10M/SF10 are deferred optional scaling studies.
- English documentation is authoritative; optional Chinese docs link to it.
- License is Apache-2.0.
- Preserve user-owned `.omx/` and `AGENTS.md`.
- Do not commit from the current dirty shared worktree unless the user explicitly asks; each task ends with a tested diff checkpoint instead.

---

### Task 1: Add the new native plan shape and metadata

**Files:**
- Modify: `duckdb_extension/src/include/tqex/native_plan.hpp`
- Modify: `duckdb_extension/src/tqex/native_plan.cpp`

**Interfaces:**
- Produces: `NativePlanKind::ORDERED_FILTERED_SCAN`
- Produces: ordered-scan metadata on `NativePlan` for output sources, sort-key specs, `LIMIT`, and `OFFSET`

- [ ] **Step 1: Add the failing shape test first**

```python
def test_clickbench_q25_q27_become_ordered_filtered_scan_candidates(self):
    for sql in (sqls[24], sqls[25], sqls[26]):
        plan_json = self.connection.execute(
            "SELECT tqex_plan_json FROM get_tqex_plan_json(?, enable_optimizer := true)",
            [sql],
        ).fetchone()[0]
        assert '"op":"ORDER_BY"' in plan_json
```

- [ ] **Step 2: Implement the lowerer**

Recognize `ORDER_BY` with one or two ASC keys, an identity projection chain, a base `seq_scan`, and pushed filters. Record direct output sources, direct sort-key sources, and optional `LIMIT/OFFSET` values on the new plan kind.

- [ ] **Step 3: Keep prepare explicit about the missing execution wiring**

`PrepareTqexPlan` must request the filter/string/sort backend features needed by the plan, but return a non-supported decision with an `EXECUTION_NOT_WIRED` message instead of claiming the plan is runnable.

- [ ] **Step 4: Verify the shape path**

Run the focused prepare/shape test and a build of the DuckDB extension.

### Task 2: Lock in Q25-Q27 regression coverage

**Files:**
- Create or modify: `test_workloads/TPCH/test_duckdb_native_ordered_filtered_scan_plan.py`

**Interfaces:**
- Consumes: `tqex_plan_json`, `tqex_hook_status()`, and ClickBench SQL strings 25-27

- [ ] **Step 1: Write the focused regression test**

```python
def test_clickbench_q25_prepares_as_ordered_filtered_scan(self):
    self.connection.execute("SET tqex_execution_mode='tqex-hybrid'")
    self.connection.execute("SET tqex_required=true")
    with self.assertRaisesRegex(Exception, "EXECUTION_NOT_WIRED"):
        self.connection.execute("PREPARE q25_ordered AS " + sqls[24])
```

- [ ] **Step 2: Add the shape assertions**

Check that the optimizer output still shows `ORDER_BY -> PROJECTION -> GET` for the supported logical slice and that Q25-Q27 remain direct SQL statements instead of query-id-specific special cases.

- [ ] **Step 3: Run the test file alone**

Run: `python -m pytest -q test_workloads/TPCH/test_duckdb_native_ordered_filtered_scan_plan.py`

Expected: pass once the new plan shape is wired.

### Task 3: Build and review

**Files:**
- Modified files from Tasks 1-2

**Interfaces:**
- Produces: compiled extension and passing focused tests

- [ ] **Step 1: Build the extension**

Run: `make -C duckdb_extension`

- [ ] **Step 2: Run the focused test file**

Run: `python -m pytest -q test_workloads/TPCH/test_duckdb_native_ordered_filtered_scan_plan.py`

- [ ] **Step 3: Review for accidental scope creep**

Confirm the diff stays inside `native_plan.hpp`, `native_plan.cpp`, and the focused test file.
