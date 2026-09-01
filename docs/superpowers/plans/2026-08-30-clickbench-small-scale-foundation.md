# ClickBench Small-Scale Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reproduce an official reduced-row ClickBench run on the RTX 4090 while transferring only each DuckDB plan's required source columns to the GPU.

**Architecture:** Keep the current JSON planner as a temporary frontend, split CPU schema planning from GPU query residency, and make scan requirements an explicit pure interface. Prepare a bounded prefix of the official CSV gzip so the exact row count drives both TQEX and DuckDB oracle execution.

**Tech Stack:** Python 3.11/3.12, standard-library CSV/gzip/urllib, PyTorch CUDA, DuckDB 1.3.0, DuckDB C++ extension.

**Spec:** `docs/superpowers/specs/2026-08-30-clickbench-small-scale-foundation-design.md`

## Global Constraints

- Use the official ClickBench CSV source `https://datasets.clickhouse.com/hits_compatible/hits.csv.gz`.
- Keep DuckDB Python and extension ABI at exactly 1.3.0 for this slice.
- Add no new project dependency; cuDF must be optional because it is not required by the execution path.
- Preserve existing full-data CLI behavior unless the new small-data command or plan-aware context is explicitly used.
- Do not count one-time data preparation or residency setup as a hot query runtime; report them separately.
- Do not claim Sirius/ClickHouse performance leadership until all systems are measured on identical data, hardware, and run rules.

---

### Task 1: Official reduced-row ClickBench data

**Files:**
- Create: `test_workloads/TPCH/prepare_clickbench.py`
- Create: `test_workloads/TPCH/test_prepare_clickbench.py`
- Modify: `readme.md`

**Interfaces:**
- Consumes: official/local CSV or CSV gzip streams.
- Produces: `prepare_clickbench_sample(source: str, output: Path, rows: int, force: bool = False) -> int` and an ignored, headerless CSV.

- [ ] **Step 1: Write failing tests for plain/gzip input, exact row count, invalid width, and overwrite refusal.**

```python
with self.assertRaises(FileExistsError):
    prepare_clickbench_sample(str(source), output, rows=2)
self.assertEqual(prepare_clickbench_sample(str(source), output, rows=2, force=True), 2)
```

- [ ] **Step 2: Run the focused tests and confirm the module is missing.**

Run: `python3 -m unittest test_workloads.TPCH.test_prepare_clickbench -v`

Expected: `ImportError` for `test_workloads.TPCH.prepare_clickbench`.

- [ ] **Step 3: Implement streaming, validation, atomic replacement, and CLI parsing with standard-library modules only.**

```python
def prepare_clickbench_sample(source: str, output: Path, rows: int, force: bool = False) -> int:
    if rows < 1:
        raise ValueError("rows must be >= 1")
    # Open local/URL and plain/gzip streams, validate every CSV record, write to a sibling temp file,
    # fsync, then os.replace only after exactly `rows` records are complete.
```

- [ ] **Step 4: Run the focused tests and compile check.**

Run: `python3 -m unittest test_workloads.TPCH.test_prepare_clickbench -v`

Expected: all tests pass.

Run: `python3 -m compileall test_workloads/TPCH/prepare_clickbench.py`

Expected: exit 0.

- [ ] **Step 5: Document the 100k-row smoke command and the distinction between smoke and comparable performance runs.**

### Task 2: Pure DuckDB scan-requirement contract

**Files:**
- Create: `src/planner/scan_requirements.py`
- Create: `test_workloads/TPCH/test_scan_requirements.py`
- Modify: `src/planner/__init__.py`

**Interfaces:**
- Consumes: exported plan dictionaries.
- Produces: `ScanRequirement(table_name: str, source_column_ids: tuple[int, ...])` and `collect_scan_requirements(plan: dict) -> tuple[ScanRequirement, ...]`.

- [ ] **Step 1: Write failing tests for nested scans, stable order, count-star empty ids, malformed ids, and conflicting repeated scans.**

```python
plan = {"op": "FILTER", "children": [{"op": "TABLE_SCAN", "params": {"table": "hits", "column_ids": [56, 11]}}]}
self.assertEqual(collect_scan_requirements(plan)[0].source_column_ids, (56, 11))
```

- [ ] **Step 2: Run the focused tests and confirm the module is missing.**

Run: `python3 -m unittest test_workloads.TPCH.test_scan_requirements -v`

Expected: `ImportError` for `src.planner.scan_requirements`.

- [ ] **Step 3: Implement iterative traversal and strict validation without importing Torch or DuckDB.**

```python
@dataclass(frozen=True)
class ScanRequirement:
    table_name: str
    source_column_ids: tuple[int, ...]
```

- [ ] **Step 4: Run focused tests and compile the planner package.**

Run: `python3 -m unittest test_workloads.TPCH.test_scan_requirements -v`

Expected: all tests pass.

### Task 3: Plan-aware GPU context

**Files:**
- Modify: `src/Query_Context/Table_Manager.py`
- Modify: `src/Query_Context/Query_Context.py`
- Modify: `src/planner/tqex_node_factory.py`
- Create: `test_workloads/TPCH/test_plan_context.py`

**Interfaces:**
- Consumes: `collect_scan_requirements(plan)` and cached CPU `Table` objects.
- Produces: `Table_Manager.create_new_context_from_plan(plan: dict, device: str) -> DB_Context`; `DB_Context.scan_column_ids: dict[str, tuple[int, ...]]`.

- [ ] **Step 1: Write failing tests proving non-contiguous original ids preserve DuckDB output order and count-star uses one sentinel column.**

```python
context = manager.create_new_context_from_plan(plan, "cpu")
self.assertEqual(context.scan_column_ids["HITS"], (56, 11))
self.assertEqual(context.get_table_by_name("HITS").column_names, ["SEARCHPHRASE", "USERID"])
```

- [ ] **Step 2: Run the focused tests and confirm the method is missing.**

Run: `.venv/bin/python -m unittest test_workloads.TPCH.test_plan_context -v`

Expected: failure naming `create_new_context_from_plan`.

- [ ] **Step 3: Implement selected-column transfer and scan metadata; preserve metadata in `clone()`.**

- [ ] **Step 4: Update `_table_scan()` to map source ids through `context.scan_column_ids`, falling back to legacy full-table behavior when absent.**

- [ ] **Step 5: Run plan-context and existing aggregate tests.**

Run: `.venv/bin/python -m unittest test_workloads.TPCH.test_plan_context -v`

Expected: all tests pass.

### Task 4: Runner and verifier residency lifecycle

**Files:**
- Modify: `test_workloads/TPCH/main.py`
- Modify: `test_workloads/TPCH/verify_clickbench.py`
- Create: `test_workloads/TPCH/test_runner_residency.py`

**Interfaces:**
- Consumes: CPU schema context, exported plan, and `create_new_context_from_plan`.
- Produces: one query-specific resident GPU context reused across its requested runs and released between query ids.

- [ ] **Step 1: Write failing mock-based tests proving the runner never calls `SELECT * FROM hits` on the CUDA device and releases each query context.**

- [ ] **Step 2: Split planning, residency setup, and measured execution so plan timing remains included in every reported run.**

- [ ] **Step 3: Apply the same context construction to the oracle verifier.**

- [ ] **Step 4: Run runner-residency tests and compile all changed Python modules.**

Run: `.venv/bin/python -m unittest test_workloads.TPCH.test_runner_residency -v`

Expected: all tests pass.

### Task 5: Reproducible environment and extension preflight

**Files:**
- Modify: `requirements.txt`
- Modify: `src/storage/tensor_string.py`
- Create: `test_workloads/TPCH/preflight.py`
- Create: `test_workloads/TPCH/test_preflight.py`
- Modify: `readme.md`

**Interfaces:**
- Consumes: filesystem paths and imported runtime versions.
- Produces: deterministic diagnostics and a non-zero exit for missing/mismatched prerequisites.

- [ ] **Step 1: Add a regression test showing `tensor_string` imports and uses the pandas encoding fallback when cuDF is unavailable.**

- [ ] **Step 2: Make cuDF optional and pin `duckdb==1.3.0`; keep acceleration when cuDF is installed.**

- [ ] **Step 3: Add preflight checks for input data, TQEX storage, extension artifact, DuckDB ABI, Torch CUDA, and requested device.**

- [ ] **Step 4: Run preflight unit tests and dependency import checks.**

Run: `.venv/bin/python -m unittest test_workloads.TPCH.test_preflight -v`

Expected: all tests pass.

### Task 6: RTX 4090 smoke and correctness evidence

**Files:**
- Generated and ignored: `test_workloads/TPCH/generate_data/hits-small-100000.csv`
- Generated and ignored: `test_workloads/TPCH/generate_data/clickbench-small-100000.duckdb`
- Generated and ignored: `test_workloads/TPCH/storage/`

**Interfaces:**
- Consumes: Tasks 1-5 and DuckDB/extension build inputs pinned to 1.3.0.
- Produces: fresh Q1/Q8/Q21/Q29 oracle results, CUDA peak memory, and cold/hot timing evidence.

- [ ] **Step 1: Prepare 100,000 official rows.**

Run: `.venv/bin/python test_workloads/TPCH/prepare_clickbench.py --rows 100000 --output test_workloads/TPCH/generate_data/hits-small-100000.csv`

Expected: exactly 100,000 records and 105 fields per record.

- [ ] **Step 2: Build and load the DuckDB 1.3.0 extension.**

Run: `make -C duckdb_extension`

Expected: `duckdb_extension/build/release/extension/tqex_planner/tqex_planner.duckdb_extension` exists and loads under `duckdb==1.3.0`.

- [ ] **Step 3: Rebuild the small TQEX storage and run the selected GPU queries.**

Run: `.venv/bin/python test_workloads/TPCH/main.py --format debug --queries 1,8,21,29 --device cuda:0 --hits-csv test_workloads/TPCH/generate_data/hits-small-100000.csv --rebuild`

Expected: four queries complete without CUDA OOM.

- [ ] **Step 4: Verify the selected results against DuckDB.**

Run: `.venv/bin/python test_workloads/TPCH/verify_clickbench.py --device cuda:0 --queries 1,8,21,29 --hits-csv test_workloads/TPCH/generate_data/hits-small-100000.csv --oracle-db test_workloads/TPCH/generate_data/clickbench-small-100000.duckdb --rebuild-oracle`

Expected: `PASS` for all four queries.

- [ ] **Step 5: Run the full 43-query small-data verifier, classify every failure, and retain the goal as active until all six original requirements have direct evidence.**

### Task 7: LibTorch filter/gather execution boundary

**Files:**
- Create: `native/CMakeLists.txt`
- Create: `native/Makefile`
- Create: `native/src/filter_ops.cpp`
- Create: `src/native/libtorch_backend.py`
- Modify: `src/storage/util.py`
- Modify: `src/storage/column.py`
- Test: `test_workloads/TPCH/test_libtorch_backend.py`

**Interfaces:**
- Consumes: CPU/CUDA `torch.Tensor` values, boolean masks, and int32/int64 row indices.
- Produces: dispatcher ops `tqex::filter_indices`, `tqex::filter_values`, and `tqex::gather_rows` plus required/fallback loading modes.

- [x] **Step 1: Add fallback and required-native behavior tests.**
- [x] **Step 2: Register the three operators in a CMake-built LibTorch shared library.**
- [x] **Step 3: Route storage mask/index operations through the backend contract.**
- [x] **Step 4: Verify CPU and RTX4090 CUDA results against Torch reference operations.**
- [x] **Step 5: Run all 43 ClickBench oracle queries with `TQEX_REQUIRE_LIBTORCH=1`.**
