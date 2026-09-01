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
```

Build native artifacts:

```bash
make -C native
env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension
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

## Commit messages

Use an intent-first subject and include useful trailers when they add context.

Example:

```text
Keep SQL-only benchmark docs aligned with the current execution path

Constraint: docs must match the verified ClickBench and native AVG slices
Tested: readme and docs pages updated, CLI help and pytest coverage checked
Scope-risk: narrow
```
