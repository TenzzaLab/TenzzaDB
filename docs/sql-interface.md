# SQL Interface

SQL text is the only public query language. The Python package is a thin connection driver; it does not parse SQL or construct query-specific pipelines.

The published package is source-only. It does not bundle the DuckDB extension or the native LibTorch library. Build them locally, then either let the repo-local default search path find `duckdb_extension/build/release/extension/tqex_planner/tqex_planner.duckdb_extension` or point `TQEX_DUCKDB_EXTENSION` / `extension_path=` at a built extension file.

## CLI

Execute inline SQL through the module entrypoint:

```bash
.venv/bin/python -m tqex sql \
  --database benchmark.duckdb \
  --mode duckdb \
  --cpu-threads 8 \
  --query "SELECT count(*) FROM hits"
```

Execute a UTF-8 SQL file and emit JSON:

```bash
.venv/bin/python -m tqex sql \
  --database benchmark.duckdb \
  --mode auto \
  --fusion auto \
  --format json \
  --file query.sql
```

Use `--file -` for stdin. Output formats are `table`, `csv`, and `json`. `--show-status` writes the TQEX support/execution snapshot to stderr so result output stays machine-readable.

## Python API

```python
import tqex

with tqex.connect(
    "benchmark.duckdb", mode="duckdb", device="auto", fusion="auto", cpu_threads=8
) as con:
    rows = con.execute("SELECT 40 + 2").fetchall()
    status = con.status()
```

`connect()` loads the pinned local extension and sets connection-local execution options.
`device` accepts `auto`, `cpu`, or `cuda:N`; the same values are exposed by CLI `--device` and DuckDB `SET tqex_device`. Hybrid `auto` can fall back from unavailable CUDA to LibTorch CPU. `tqex-gpu` never silently downgrades to CPU.
`cpu_threads` and CLI `--cpu-threads` accept 1 through 8 and default to 8.
DuckDB applies the value per connection. LibTorch's intra-op pool is
process-global; TQEX refreshes it from the active driver setting whenever it
creates a native batch. Larger values are rejected before opening the database,
so concurrent connections can change the value but can never exceed 8 cores.

`fusion` and CLI `--fusion` accept `off`, `auto`, or `required` and set the connection-local `tqex_expression_fusion` option. `off` always uses the separate filter/expression ATen path. `auto` selects the production-qualified CPU filtered-linear provider for a same-column INT32 comparison plus affine SUM/COUNT plan and otherwise keeps the mature ATen path. `required` also exposes other numeric types and the slower generic CPU scalar provider or fails during prepare when no provider is available. CUDA and ROCm currently remain on the device-neutral unfused path.

## Modes and fallback

- `duckdb`: always keep the complete DuckDB CPU plan.
- `tqex-gpu`: require a complete TQEX plan and CUDA-capable native operators.
- `tqex-hybrid`: require a complete TQEX plan; placement occurs only inside the TQEX runtime.
- `auto`: select one complete engine at prepare time.

`--require-native` sets `tqex_required=true`. Unsupported lowering fails before execution with `NATIVE_PLAN_UNAVAILABLE` plus a stable support code/path. This flag is mandatory for workload migration claims.

## Status fields

`connection.status()` reads `tqex_hook_status()` without changing its counters. Key fields include:

- requested mode and selected engine;
- support code, message, and plan path;
- native physical child count;
- native plan/execution counters;
- DuckDB fallback counters;
- native backend errors.
- maximum CPU core cap (`max_cpu_cores`, currently 8).
- expression fusion policy and whether a fused provider was selected.

There is no partial-offload mode. `auto` reports either `selected_engine=tqex` for a complete childless plan or `selected_engine=duckdb` for the untouched DuckDB plan.

## Benchmark selectors

ClickBench and TPC-H runners accept query IDs only to select bundled canonical SQL. The selected SQL goes through the same connection API as user-provided SQL.
