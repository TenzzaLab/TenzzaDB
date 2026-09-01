# SQL-Native Foundation Implementation Plan

> **For agentic workers:** execute task-by-task under the workspace `AGENTS.md`. The installed environment does not expose the optional `superpowers:executing-plans` skill, so use the standard executor role with independent review gates.

**Goal:** Establish the whole-query execution contract, SQL CLI/API, canonical TPC-H harness, and first childless TQEX execution root needed for full ClickBench and TPC-H migration.

**Architecture:** DuckDB remains the SQL frontend and either keeps the complete DuckDB CPU plan or replaces it with one childless `PhysicalTqexExecution`. This foundation adds explicit `duckdb`, `tqex-gpu`, `tqex-hybrid`, and `auto` modes, then proves the contract with a constant/empty native plan before relational operators are ported. TPC-H queries come from the pinned DuckDB TPC-H extension and are executed as SQL, never as hand-written Python functions.

**Tech Stack:** DuckDB 1.3 C++ extension, C++11 extension ABI, LibTorch/PyTorch 2.11, Python 3.12 thin CLI, pytest/unittest, DuckDB TPC-H extension.

**Spec:** `docs/superpowers/specs/2026-08-30-sql-native-dual-workload-engine-design.md`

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

### Task 1: Engine-mode and required-native contract

**Files:**
- Create: `duckdb_extension/src/include/tqex_execution_mode.hpp`
- Create: `duckdb_extension/src/tqex_execution_mode.cpp`
- Modify: `duckdb_extension/src/tqex_extension.cpp`
- Modify: `duckdb_extension/src/tqex_optimizer_hook.cpp`
- Modify: `duckdb_extension/src/include/tqex_optimizer_hook.hpp`
- Modify: `duckdb_extension/CMakeLists.txt`
- Test: `test_workloads/TPCH/test_duckdb_execution_modes.py`

**Interfaces:**
- Produces: `enum class TqexExecutionMode { DUCKDB, TQEX_GPU, TQEX_HYBRID, AUTO }`
- Produces: `TqexExecutionMode GetTqexExecutionMode(ClientContext &)`
- Produces: `bool IsTqexRequired(ClientContext &)`
- Produces DuckDB settings: `tqex_execution_mode`, `tqex_required`

- [ ] **Step 1: Write mode parsing tests**

```python
def test_mode_settings_are_connection_local(self):
    left = self.connect()
    right = self.connect()
    left.execute("SET tqex_execution_mode='duckdb'")
    right.execute("SET tqex_execution_mode='auto'")
    assert left.execute("SELECT current_setting('tqex_execution_mode')").fetchone()[0] == "duckdb"
    assert right.execute("SELECT current_setting('tqex_execution_mode')").fetchone()[0] == "auto"
```

- [ ] **Step 2: Run the test and confirm RED**

Run: `TQEX_TEST_DUCKDB_HOOK_REQUIRED=1 .venv/bin/python -m pytest -q test_workloads/TPCH/test_duckdb_execution_modes.py`

Expected: binder/catalog error because the settings are not registered.

- [ ] **Step 3: Register and parse settings**

Use DuckDB extension options with connection-local lookup:

```cpp
config.AddExtensionOption("tqex_execution_mode", "Whole-query execution engine",
                          LogicalType::VARCHAR, Value("auto"));
config.AddExtensionOption("tqex_required", "Fail instead of whole-query DuckDB fallback",
                          LogicalType::BOOLEAN, Value::BOOLEAN(false));
```

Reject values outside `duckdb|tqex-gpu|tqex-hybrid|auto` with `InvalidInputException`.

- [ ] **Step 4: Enforce whole-query behavior in the hook**

`duckdb` returns without capture/rewrite. `auto` may retain the DuckDB plan. `tqex-gpu` and `tqex-hybrid` require a complete native plan; until Task 6 provides one, they fail with stable reason `NATIVE_PLAN_UNAVAILABLE` rather than installing `PhysicalTqexHandoff`.

- [ ] **Step 5: Verify**

Run the mode test, existing hook tests, and extension build. Expected: all pass, and `duckdb` mode leaves all TQEX counters unchanged.

---

### Task 2: Stable support decisions and observability

**Files:**
- Create: `duckdb_extension/src/include/tqex_support.hpp`
- Create: `duckdb_extension/src/tqex_support.cpp`
- Modify: `duckdb_extension/src/tqex_optimizer_hook.cpp`
- Modify: `duckdb_extension/src/include/tqex_optimizer_hook.hpp`
- Test: `test_workloads/TPCH/test_duckdb_execution_modes.py`

**Interfaces:**
- Produces: `enum class TqexSupportCode`
- Produces: `struct TqexSupportDecision { bool supported; TqexSupportCode code; string message; string plan_path; }`
- Produces status columns: `selected_engine`, `requested_mode`, `support_code`, `support_message`, `native_physical_children`, `duckdb_fallbacks`

- [ ] **Step 1: Add failing status tests**

Assert that a direct status read is observer-free and an unsupported required query reports a stable code, not a free-form exception only.

- [ ] **Step 2: Implement support-code serialization**

Initial codes:

```cpp
enum class TqexSupportCode : uint8_t {
    SUPPORTED,
    MODE_DUCKDB,
    NATIVE_PLAN_UNAVAILABLE,
    UNSUPPORTED_LOGICAL_OPERATOR,
    UNSUPPORTED_EXPRESSION,
    UNSUPPORTED_TYPE,
    BACKEND_UNAVAILABLE,
    MEMORY_ADMISSION_REJECTED
};
```

- [ ] **Step 3: Make status query-safe**

Preserve the current plan-recursion exemption and per-execution table-function state. Status reads must not alter plan/execution counters.

- [ ] **Step 4: Verify**

Run prepared/direct status tests twice and compare snapshots exactly.

---

### Task 3: SQL-first Python API and CLI

**Files:**
- Create: `pyproject.toml`
- Create: `tqex/__init__.py`
- Create: `tqex/connection.py`
- Create: `tqex/cli.py`
- Create: `tqex/__main__.py`
- Test: `test/test_sql_cli.py`

**Interfaces:**
- Produces: `tqex.connect(database: str = ':memory:', *, mode='auto', require_native=False)`
- Produces CLI: `python -m tqex sql --database PATH --mode MODE (--query SQL | --file PATH)`

- [ ] **Step 1: Write API/CLI RED tests**

```python
def test_execute_user_sql_in_duckdb_mode(tmp_path):
    con = tqex.connect(str(tmp_path / "db.duckdb"), mode="duckdb")
    assert con.execute("SELECT 40 + 2").fetchone() == (42,)

def test_cli_requires_exactly_one_sql_source(runner):
    result = runner("sql", "--query", "SELECT 1", "--file", "q.sql")
    assert result.returncode != 0
```

- [ ] **Step 2: Add minimal package metadata**

```toml
[project]
name = "tqex"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = ["duckdb==1.3.0", "torch==2.11.0"]
```

- [ ] **Step 3: Implement thin connection driver**

The driver loads the local extension, sets `tqex_execution_mode` and `tqex_required`, and delegates SQL unchanged to DuckDB. It exposes `status()` but contains no SQL parser or operator logic.

- [ ] **Step 4: Implement output formats**

Support table, CSV, and JSON. Stream rows rather than calling pandas for arbitrary results.

- [ ] **Step 5: Verify**

Run module-entrypoint tests from a non-repository working directory.

---

### Task 4: Build and expose the pinned TPC-H extension

**Files:**
- Modify: `duckdb_extension/extension_config.cmake`
- Create: `test_workloads/tpch/__init__.py`
- Create: `test_workloads/tpch/paths.py`
- Create: `test_workloads/tpch/prepare_tpch.py`
- Test: `test_workloads/tpch/test_prepare_tpch.py`

**Interfaces:**
- Produces local artifact: `duckdb_extension/build/release/extension/tpch/tpch.duckdb_extension`
- Produces command: `python -m test_workloads.tpch.prepare_tpch --scale-factor SF --database PATH`

- [ ] **Step 1: Add TPCH extension to the pinned build**

```cmake
duckdb_extension_load(tpch
    SOURCE_DIR ${CMAKE_CURRENT_LIST_DIR}/../third_party/duckdb/extension/tpch)
```

Use the exact API accepted by DuckDB 1.3 extension tooling; verify the loadable artifact rather than assuming the snippet is sufficient.

- [ ] **Step 2: Write generator RED tests**

Generate SF0.01 into a temporary database and assert the eight canonical tables and deterministic row counts.

- [ ] **Step 3: Implement generator**

Load the local extension by absolute path and execute:

```sql
CALL dbgen(sf = ?, overwrite = true);
```

Refuse to overwrite an existing database without `--force`.

- [ ] **Step 4: Verify**

Build, generate SF0.01, and query `tpch_queries()` to confirm 22 SQL strings.

---

### Task 5: Canonical TPC-H SQL runner and oracle verifier

**Files:**
- Create: `test_workloads/tpch/queries.py`
- Create: `test_workloads/tpch/run_tpch.py`
- Create: `test_workloads/tpch/verify_tpch.py`
- Test: `test_workloads/tpch/test_tpch_harness.py`

**Interfaces:**
- Produces: `load_tpch_queries(connection) -> list[str]`
- Produces runner modes identical to the SQL CLI modes
- Produces JSON records with `qid`, `status`, `engine`, `fallbacks`, `elapsed`

- [ ] **Step 1: Write query-source tests**

Assert exactly 22 non-empty SQL statements from `tpch_queries()` and reject the legacy `queries/Q*.py` functions as an execution source.

- [ ] **Step 2: Write oracle comparison tests**

At SF0.01, run DuckDB mode and TQEX mode against the same database. Compare names, logical types, nulls, row counts, numeric tolerances, and ordering required by SQL.

- [ ] **Step 3: Implement runner/verifier**

The runner sends each canonical SQL string through `tqex.connect`. Query IDs only select SQL. Required-native mode records a failure for any unsupported query; it never silently accepts DuckDB output as TQEX output.

- [ ] **Step 4: Verify**

Run all 22 in DuckDB mode first. TQEX required mode is expected to expose a machine-readable support gap until operator migration completes.

---

### Task 6: NativePlan IR and childless constant execution

**Files:**
- Create: `duckdb_extension/src/include/tqex/native_plan.hpp`
- Create: `duckdb_extension/src/tqex/native_plan.cpp`
- Create: `duckdb_extension/src/include/tqex/native_lowerer.hpp`
- Create: `duckdb_extension/src/tqex/native_lowerer.cpp`
- Create: `duckdb_extension/src/include/tqex/physical_tqex_execution.hpp`
- Create: `duckdb_extension/src/tqex/physical_tqex_execution.cpp`
- Modify: `duckdb_extension/src/tqex_optimizer_hook.cpp`
- Test: `test_workloads/TPCH/test_duckdb_whole_query_execution.py`

**Interfaces:**
- Produces immutable `NativePlan`
- Produces `TqexSupportDecision LowerTqexPlan(const LogicalOperator &, NativePlan &)`
- Produces childless `PhysicalTqexExecution`

- [ ] **Step 1: Add RED whole-query tests**

```python
def test_required_tqex_constant_query_has_no_duckdb_children(self):
    con = connect(mode="tqex-gpu", require_native=True)
    assert con.execute("SELECT 42").fetchone() == (42,)
    status = status_dict(con)
    assert status["selected_engine"] == "tqex"
    assert status["native_physical_children"] == 0
    assert status["duckdb_fallbacks"] == 0
```

- [ ] **Step 2: Define the minimal immutable IR**

Initial node kinds are `CONSTANT`, `VALUES`, and `EMPTY_RESULT`, with exact output types and validity.

- [ ] **Step 3: Lower complete trivial plans**

Copy values out of DuckDB expressions during prepare. Do not retain pointers into a mutable logical plan.

- [ ] **Step 4: Implement childless source**

`PhysicalTqexExecution::IsSource()` returns true, `children` remains empty, and `GetData()` emits result chunks directly from `NativePlan` state.

- [ ] **Step 5: Preserve whole-query fallback semantics**

In `auto`, unsupported SQL keeps the untouched DuckDB root. In required TQEX modes, the same SQL fails during prepare with a stable support code.

- [ ] **Step 6: Verify direct and prepared execution**

Run constants, values, empty results, parameters, repeated prepared execution, cancellation, and status observer tests.

---

### Task 7: English-first Apache-2.0 repository baseline

**Files:**
- Create: `LICENSE`
- Create: `README.zh-CN.md`
- Create: `CODE_OF_CONDUCT.md`
- Create: `SUPPORT.md`
- Create: `CITATION.cff`
- Create: `CHANGELOG.md`
- Create: `.github/ISSUE_TEMPLATE/bug_report.yml`
- Create: `.github/ISSUE_TEMPLATE/feature_request.yml`
- Create: `.github/ISSUE_TEMPLATE/benchmark.yml`
- Create: `.github/PULL_REQUEST_TEMPLATE.md`
- Modify: `README.md`
- Modify: `CONTRIBUTING.md`
- Modify: `SECURITY.md`
- Modify: `docs/architecture.md`
- Modify: `docs/sql-interface.md`
- Modify: `docs/roadmap.md`

**Interfaces:**
- English docs are authoritative.
- Chinese README is a concise translation and links to English.
- Apache-2.0 is the repository license selected by the user.

- [ ] **Step 1: Install the unmodified Apache-2.0 text**

Use the canonical Apache Software Foundation license text. Add `SPDX-License-Identifier: Apache-2.0` to new project-owned C/C++ files where practical; do not modify third-party licenses.

- [ ] **Step 2: Correct current-vs-target architecture docs**

Document the historical Python/AVG scaffold as removed and the childless whole-query runtime as the only public TQEX execution boundary.

- [ ] **Step 3: Add community-health files**

Use GitHub-recognized paths and include benchmark-specific issue fields: hardware, driver, dataset/SF, mode, cold/hot state, and exact command.

- [ ] **Step 4: Verify documentation commands**

Add a docs command-check test that extracts or enumerates every Quickstart command. Mark data/network/GPU commands as environment-gated and run all local help/build/test commands.

---

### Task 8: Foundation integration gate

**Files:**
- Modify: `README.md`
- Modify: `docs/roadmap.md`
- Create: `docs/support-matrix.md`
- Create: `docs/benchmarks/tpch-foundation.json`

- [ ] **Step 1: Run builds**

Run `make -C native` and the DuckDB extension build with the pinned toolchain.

- [ ] **Step 2: Run unit/integration suites**

Run existing ClickBench tests, new mode/CLI/TPC-H tests, and CUDA-required native tests.

- [ ] **Step 3: Preserve the ClickBench oracle**

Re-run all 43 at 1M and require 43 PASS.

- [ ] **Step 4: Record TPC-H foundation state**

Run all 22 in DuckDB mode at SF0.01 and record required-native support failures by stable reason. This artifact is the starting burn-down matrix, not a success claim.

- [ ] **Step 5: Independent review**

Review whole-query exclusivity, status correctness, SQL-only input, reproducibility, and documentation honesty before starting scan/operator migration.

---

## Follow-on plans

This foundation intentionally does not pretend to implement every operator. Subsequent plans, each with its own test/review gate, are required for:

1. native scan + filter + projection;
2. generic aggregate and grouped aggregate;
3. join kinds + subquery/delim semantics;
4. order/top-N/CTE/result streaming;
5. pure-GPU scheduler;
6. internal CPU/GPU fragment scheduler and bounded exchange;
7. machine-readable >=2x gates against legacy Python TQEX at SF10 and ClickBench 10M, reported separately for pure GPU and hybrid with an 8-core CPU cap;
8. optimization at those same scales against Sirius and ClickHouse.
