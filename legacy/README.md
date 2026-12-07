# Legacy Pre-Native Python Engine Archive

This directory preserves historical files from the pre-native Python prototype of TQEX (`src/`, `config.py`, and `src`-dependent workload/test scripts) for git history and provenance reference.

## Status

- **Archived / unsupported**: Nothing in the active TQEX engine (`tqex/`, `duckdb_extension/`, `native/`), active test suites (`test/`), or active workloads (`test_workloads/`) imports from `legacy/`.
- **Active replacement**: All production query execution now runs through the native DuckDB C++ optimizer extension (`duckdb_extension/`), LibTorch/GPU native kernel library (`native/`), and the public `tqex` Python package (`tqex/`).

## Layout

- `legacy/python_engine/src/`: Original Python operator/storage/planner prototype and `src/native/libtorch_backend.py`.
- `legacy/python_engine/config.py`: Original global Python configuration module.
- `legacy/tests/`: Retired unit tests for the legacy Python planner bridge (`test_duckdb_tqex_bridge.py`).
- `legacy/workloads/clickbench/`: Retired `src`/`config`-dependent ClickBench runner, baseline worker, metadata, and Python-engine unit tests (`main.py`, `origin_main_baseline*.py`, `test_libtorch_backend.py`, etc.).
- `legacy/workloads/tpch/`: Retired legacy TPC-H metadata preparation script and tests (`prepare_legacy_tpch.py`).
