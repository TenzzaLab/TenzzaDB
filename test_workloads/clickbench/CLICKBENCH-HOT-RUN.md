# ClickBench Hot Run comparison

Run the benchmark against a loaded DuckDB-format copy of the ClickBench dataset.

```sh
.venv/bin/python -m test_workloads.clickbench.benchmark_native_vs_duckdb \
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

On ROCm, TQEX can use query-local fixed-width paths in a fresh process.
Q30 reduces the shared signed integer SUM and non-NULL count on the GPU,
then derives the affine SUM outputs. Q36 counts integer groups on the
GPU and evaluates the proven affine keys for the selected groups.
Q43 applies storage predicates first and counts the surviving timestamp
minute bins on the GPU. The minute histogram is bounded by the number
of selected rows and the actual timestamp span. Unsupported timestamps
or a capacity miss resume the general native path with a fresh cursor.

For selective grouping on two raw integer or date columns, the ROCm path
uses parallel storage scans and packs both fixed-width keys directly from
the filtered vectors before exact GPU counting.

Filtered text count windows with an offset can stage a bounded number of
surviving keys, then allocate the GPU count table from that row count and
submit a single packet. A capacity miss resumes the streaming scan.

A read-only late-materialized Top-N on one timestamp may start with a
bounded storage range. If the range yields the whole window, the GPU
ranks those rows and fetches their payload. An inconclusive or oversized
probe resumes the ordinary native scan.

The same approach applies to a timestamp window that filters one binary
string column for nonempty values. The narrower range preserves ties
and any secondary sort on that string.

The default system reset uses Linux `drop_caches`. On systems where that is
unavailable, `--hot-cache-reset database` selects a labeled approximation
using advisory file-page eviction on the database. The same Python
SQL-to-materialized-rows timer is used on both embedded engines, with setup
excluded. The upstream DuckDB entry uses its CLI timer. Keep these
differences in mind when comparing against public leaderboard results.

The regular paired-residency benchmark is available through the same module
with its warmup and run parameters. The strict first-execution mode serves
first-execution regression checks.
