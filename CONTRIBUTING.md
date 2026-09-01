# Contributing

Thanks for improving TQEX.

By submitting a contribution, you agree that it is licensed under Apache-2.0.

## Workflow

- Keep changes small and focused.
- Update documentation when behavior changes.
- Prefer explicit verification over assumptions.
- Do not commit generated CSV files, DuckDB databases, or build outputs.
- Keep SQL as the public input; do not add production hand-written query pipelines.
- Preserve whole-query engine exclusivity. Native plans must not contain DuckDB physical children.
- Add a stable support reason and required-native test for every new lowering boundary.

## Useful commands

Set up the Python environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install cmake ninja pytest
```

The DuckDB extension uses version-matched source checkouts:

```bash
git clone --depth 1 --branch v1.3.0 https://github.com/duckdb/duckdb.git third_party/duckdb
git clone --depth 1 --branch v1.3.0 https://github.com/duckdb/extension-ci-tools.git third_party/extension-ci-tools
```

Build native artifacts:

```bash
make -C native
env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension
```

The native production build uses C++20. Before changing language-level or toolchain-sensitive code, also run the warning-clean C++23 canary:

```bash
make -C native canary-cxx23
```

Run the most relevant tests for the benchmark path:

```bash
.venv/bin/python -m pytest -q \
  test_workloads/TPCH/test_prepare_clickbench.py \
  test_workloads/TPCH/test_runner_residency.py \
  test_workloads/TPCH/test_libtorch_backend.py \
  test_workloads/TPCH/test_libtorch_aggregate_c_api.py \
  test_workloads/TPCH/test_duckdb_hook.py \
  test_workloads/TPCH/test_duckdb_native_aggregate_plan.py
```

Run the SQL/TPC-H foundation tests for frontend or optimizer changes:

```bash
.venv/bin/python -m pytest -q \
  test/test_sql_cli.py \
  test_workloads/TPCH/test_duckdb_execution_modes.py \
  test_workloads/TPCH/test_duckdb_whole_query_execution.py \
  test_workloads/tpch/test_prepare_tpch.py \
  test_workloads/tpch/test_tpch_harness.py
```

Run documentation and public API contracts for repository-facing changes:

```bash
.venv/bin/python -m pytest -q \
  test/test_documentation.py \
  test/test_sql_cli.py \
  test/test_duckdb_tqex_bridge.py
```

## Workload evidence

- Keep every DuckDB connection at eight CPU threads or fewer.
- Use a 6 GB connection memory limit and an explicit `.duckdb-tmp/` spill directory for workload verification.
- Run ClickBench 1M and TPC-H SF1 before 10M/SF10. Never run ClickBench 100M or TPC-H above SF10 through the repository verifiers.
- For required-native changes, report query IDs, mode, device, scale, exact oracle result, selected engine, and zero DuckDB fallback.
- For performance changes, report identical SQL/data/device/hotness/materialization rules. Only full ClickBench 10M and TPC-H SF10 results can satisfy the final 2x-vs-legacy-Python gate.

## Commit messages

Use an intent-first subject and include useful trailers when they add context.

Example:

```text
Keep SQL-only benchmark docs aligned with the current execution path

Constraint: docs must match the verified ClickBench and native AVG slices
Tested: readme and docs pages updated, CLI help and pytest coverage checked
Scope-risk: narrow
```
