# Repository Guidelines

## Project Layout

`tqex/` is the public Python package and SQL/CLI entry point. The migration-era Python engine remains under `src/`, with storage in `src/storage/`, operators in `src/execution/operator/`, and DuckDB planning in `src/planner/`. The C++20 LibTorch backend and C ABI live in `native/`; public C headers belong in `native/include/` and implementations in `native/src/`. The DuckDB extension is under `duckdb_extension/`. ClickBench tooling uses the historical `test_workloads/TPCH/` path, while canonical TPC-H tooling uses `test_workloads/tpch/`. Treat `test/` as a mixture of contract tests and profiling experiments.

## Setup, Build, and Run

Use Python 3.11+ and the pinned versions in `requirements.txt` (`duckdb==1.3.0`, `torch==2.11.0`).

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install cmake ninja pytest
make -C native
env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension
```

The extension build requires DuckDB and extension-ci-tools v1.3.0 checkouts under `third_party/`. Exercise the public interface with `.venv/bin/python -m tqex sql`; do not add production hand-written query pipelines.

## Architecture and Coding Rules

Keep SQL as the public input and preserve whole-query engine ownership: a query runs entirely in DuckDB, `tqex-gpu`, or `tqex-hybrid`. Native plans must be childless and must never splice DuckDB physical operators into TQEX execution. Unsupported `--require-native` plans must fail with a stable support reason, not silently fall back.

Use four spaces and `snake_case`/`PascalCase`/`UPPER_CASE` in Python. Follow nearby C++ style, compile the production backend as C++20, keep the C++23 canary warning-clean, keep ABI declarations in `native/include/`, and avoid exposing LibTorch objects through the C ABI. Preserve legacy mixed-case Python paths rather than renaming them incidentally. Reuse existing helpers and add no dependency without an explicit need.

## Verification

Run the smallest relevant test first, then the boundary suite:

```bash
make -C native test
.venv/bin/python -m pytest -q test/test_sql_cli.py test/test_duckdb_tqex_bridge.py
.venv/bin/python -m pytest -q test_workloads/TPCH/test_duckdb_execution_modes.py test_workloads/TPCH/test_duckdb_whole_query_execution.py
```

For native changes, add or update the matching `test_libtorch_*_c_api.py` test. For lowering changes, add required-native coverage and assert zero fallback. GPU tests require `TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:0` and real GPU access. Keep DuckDB connections at eight CPU threads or fewer. Use bounded ClickBench/TPC-H data before 10M/SF10 gates, and record device, query IDs, scale, and oracle.

## Changes and Data Safety

Keep diffs focused and update documentation when behavior changes. Use intent-first commit subjects and useful Lore trailers such as `Tested:`, `Scope-risk:`, and `Not-tested:`. Do not commit `.venv/`, `native/build/`, extension builds, generated CSV or DuckDB files, benchmark storage, `.duckdb-tmp/`, or machine-specific paths.
