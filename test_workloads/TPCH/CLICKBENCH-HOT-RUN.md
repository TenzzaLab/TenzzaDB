# ClickBench Hot Run comparison

Run the benchmark against a loaded DuckDB-format copy of the ClickBench dataset.

```sh
.venv/bin/python -m test_workloads.TPCH.benchmark_native_vs_duckdb \
  --hot-run --device cuda:0 --queries all \
  --database /path/to/clickbench-full.duckdb --results-json hot.json
```

The hot-only comparison runs three independent processes for each query and
engine, in separate three-execution blocks. It resets caches once before each
block. The first execution warms the filesystem cache, and the smaller of the
second and third query times is the Hot Run value when both succeed. The
DuckDB oracle validates the retrieved rows after both blocks. The report
records the raw attempts, checks, Hot Run values, win count, and the
two-engine ratio using the ClickBench 10 ms shift and geometric mean.
This mode uses upstream DuckDB's byte-length SQL in Q28 and Q29. Failed
query attempts are reported with a null duration and the failure reason.
For grouped averages, TQEX evaluates `strlen(VARCHAR)` from the original byte
offsets. Unicode character counts still use the separate `length` transform.

The default system reset uses Linux `drop_caches`. On systems where that is
unavailable, `--hot-cache-reset database` selects a labeled approximation
using advisory file-page eviction on the database. The same Python
SQL-to-materialized-rows timer is used on both embedded engines, with setup
excluded. The upstream DuckDB entry uses its CLI timer. Keep these
differences in mind when comparing against public leaderboard results.

The regular paired-residency benchmark is available through the same module
with its warmup and run parameters. The strict first-execution mode serves
first-execution regression checks.
