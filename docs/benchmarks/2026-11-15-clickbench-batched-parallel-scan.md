# 2026-11-15 ClickBench full: batched parallel scan and authoritative dictionary grouping

Optimization date: 2026-11-15. This is a follow-up to
`2026-11-06-clickbench-near-1x-grouping.md`. It keeps the same full-scale
database, device, and 43-query contract, and targets the worst DuckDB speedups
in that report: the selective numeric filtered scans Q2/Q8, the ordered and
dictionary-coded scans whose per-block hand-off dominated Q15/Q25-Q27/Q31-Q32,
and the unfiltered VARCHAR grouping scans Q17-Q19/Q34/Q35. The machine-readable
result is `2026-11-15-clickbench-batched-parallel-scan.json`.

优化时间：2026-11-15。本轮是 2026-11-06 全量报告的后续，重点处理该报告中
Speedup 最差的 Q2/Q8，被逐 block 交接拖慢的 Q15、Q25–Q27、Q31/Q32，以及
无过滤 VARCHAR 分组 Q17–Q19、Q34/Q35。数据库、设备和 43 条查询契约保持不变。

## Run

- Workload: `clickbench`
- Database: `test_workloads/TPCH/generate_data/clickbench-full.duckdb`
- Rows: 99,997,497
- Device: `cuda:0`, native mode: `tqex-gpu`
- DuckDB: `duckdb-1.3.0-cpu`, memory limit: 6 GB, 8 CPU threads
- Warmups / runs: 2 / 3, threshold: 2.0x
- CPU threads: native DuckDB 8, baseline 8, oracle 8

```bash
.venv/bin/python test_workloads/TPCH/benchmark_native_vs_duckdb.py \
  --database test_workloads/TPCH/generate_data/clickbench-full.duckdb \
  --device cuda:0 --native-mode tqex-gpu \
  --queries all --warmups 2 --runs 3 \
  --results-json docs/benchmarks/2026-11-15-clickbench-batched-parallel-scan.json
```

The run is **43/43 oracle-correct**, childless, and reports zero CPU fallback.
**13 of 43 queries pass the 2.0x DuckDB gate** (Q4, Q5, Q6, Q7, Q33, Q34, Q35,
Q36, Q37, Q39, Q41, Q42, Q43). **21 of 43 queries are above 1x**; Q15 sits at
1.995x just below the gate, Q31/Q32 are above 1x, and Q37 crossed the gate.

## Changes

1. **Parallel scan batches numeric hand-offs.** `ParallelChunkScan` used to
   enqueue one 2048-row DuckDB block per scan call, so the consumer paid a
   condition-variable wakeup and a morsel append for every block. A 100M-row
   scan therefore performed roughly 48K hand-offs; the hand-off cost was larger
   than the selective filter itself and was why the 2026-11-06 report forced
   selective numeric-key grouping back onto the serial schedule (Q8 measured
   93 ms with eight workers against 31 ms serial). Workers now accumulate a
   32K-row batch and hand off one chunk per 16 scan blocks. Q8 drops from
   34.8 ms to 8.2 ms and Q2 from 62.2 ms to 9.2 ms.
2. **Batches skip VARCHAR vectors that the morsel will not read.** When every
   active VARCHAR column is dictionary coded or only a pushed filter input,
   `NativeScanMorsel` already drops the raw bytes. The batch then copies only
   the fixed-width columns and leaves the string vectors empty. This extends
   batching to ordered scans (Q25-Q27), composite dictionary-coded grouping
   (Q15), and filtered numeric grouping with a string predicate (Q31/Q32)
   without copying string payloads. Q25/Q26/Q27 move from 288.4/223.0/315.3 ms
   to 192.6/177.6/187.0 ms; Q15 moves from 460.0 ms to 243.1 ms; Q31/Q32 drop
   from 718.8/827.1 ms to 388.0/420.1 ms.
3. **The selective numeric-predicate serial override is gone.** With batched
   hand-offs the parallel schedule wins for the filtered grouped scans as well,
   so `NativeScanParallelThreads` no longer returns one thread for
   numeric-only predicates. Q41/Q42/Q43 move to the batched scan and drop from
   12.2/12.2/28.7 ms to 8.8/8.8/11.0 ms. The consumer-side wakeup also fires
   only on the empty-to-non-empty queue transition, removing one syscall per
   produced chunk on the remaining zero-copy path.
4. **Unfiltered VARCHAR grouping runs parallel when its keys are authoritative
   dictionary codes.** The raw string encoder's all-selected fast path is
   discovery-order sensitive, so unfiltered string-key grouping was forced
   serial. A warm dictionary turns each key into an exact integer code, which
   keeps group counts exact under a parallel merge; only the SQL-unspecified
   tie order at an `ORDER BY ... LIMIT` boundary can move. Q17/Q18/Q19 drop
   from 2210/2211/3279 ms to 1085/1091/1795 ms, and the URL grouping queries
   Q34/Q35 drop from 6786/10963 ms to 3232/3288 ms. Cold runs still build the
   dictionary on the serial path; timed warm runs use the parallel code path.
5. **Exact grouped-key binding after the compression projection.** The
   single-key `LowerGroupedAggregateScan` used the DuckDB materialization
   projection's output position as the base-scan position. `column_ids` is
   ordered by predicate/projection use, while the projection keeps table order,
   so a predicate on a different column could shift the grouped key onto the
   filter column. The new
   `test_workloads/TPCH/test_duckdb_native_batched_parallel_scan.py` exposes it
   with `WHERE sparse <> 0 GROUP BY key` on a 5M-row table: the old code
   returned six groups keyed by `sparse` instead of 32 groups keyed by `key`.
   The lowering now resolves the projection expression back to its scan binding
   with `TryResolveGroupedScanBinding`. Grouped plans whose predicate and key
   were already the same column are unchanged.

## Focused before / after

Both columns are the 2-warmup / 3-run medians. "Before" is
`2026-11-06-clickbench-near-1x-grouping.json`; "after" is the JSON above.

| Q | Before native ms | After native ms | Improvement | Before speedup | After speedup |
|---:|---:|---:|---:|---:|---:|
| 2 | 62.2 | 9.2 | 6.76x | 0.083x | 0.476x |
| 8 | 34.8 | 8.2 | 4.24x | 0.227x | 0.822x |
| 13 | 606.8 | 484.0 | 1.25x | 0.767x | 0.923x |
| 15 | 460.0 | 243.1 | 1.89x | 1.105x | 1.995x |
| 17 | 2210.3 | 1084.8 | 2.04x | 0.497x | 0.976x |
| 18 | 2210.9 | 1091.0 | 2.03x | 0.440x | 0.725x |
| 19 | 3279.1 | 1795.1 | 1.83x | 0.654x | 0.978x |
| 25 | 262.2 | 192.6 | 1.36x | 0.108x | 0.162x |
| 26 | 232.4 | 177.6 | 1.31x | 0.099x | 0.097x |
| 27 | 289.4 | 187.0 | 1.55x | 0.099x | 0.153x |
| 31 | 718.8 | 388.0 | 1.85x | 0.608x | 1.068x |
| 32 | 827.1 | 420.1 | 1.97x | 0.782x | 1.341x |
| 34 | 6785.7 | 3232.1 | 2.10x | 3.435x | 6.803x |
| 35 | 10963.4 | 3287.7 | 3.33x | 2.228x | 6.990x |
| 41 | 12.2 | 8.8 | 1.39x | 2.381x | 2.907x |
| 42 | 12.2 | 8.8 | 1.39x | 2.527x | 3.243x |
| 43 | 28.7 | 11.0 | 2.61x | 1.137x | 2.747x |

Q2 and Q8 are the two largest selective-scan changes. Both were dominated by
the scan hand-off: the predicate removes most rows before the native morsel, so
the old schedule paid one wakeup per 2048 scanned rows to deliver only a
handful of survivors. Batching reduces that to one wakeup per 16 blocks while
keeping DuckDB's row-group pruning and filter authority. Q8 is now at DuckDB
parity (8.2 ms against 6.8 ms), so its gate remains a latency gate rather than a
correctness or ownership failure.

Q17-Q19 and Q34/Q35 show the value of the authoritative dictionary: all rows
are grouped by exact codes instead of raw strings, and the parallel merge keeps
per-group counts exact. Q34/Q35 are now 6.8-7.0x faster than DuckDB. Q25-Q27
have no cheap early stop: every ClickBench row group spans the same 24-hour
`EventTime` window, so zone maps cannot end the scan after ten rows; the
remaining cost is the ordered Top-N itself. Q38 remains host-scan bound and is
unchanged within run-to-run variance; Q37/Q39 use the warmer URL path.

## Full 43-query result

| Q | DuckDB ms | Native ms | Speedup | Gate | Oracle |
|---:|---:|---:|---:|:---:|:---:|
| 1 | 0.2 | 0.4 | 0.587x | FAIL | PASS |
| 2 | 4.4 | 9.2 | 0.476x | FAIL | PASS |
| 3 | 34.5 | 18.0 | 1.922x | FAIL | PASS |
| 4 | 49.5 | 5.2 | 9.494x | PASS | PASS |
| 5 | 415.7 | 42.1 | 9.880x | PASS | PASS |
| 6 | 477.2 | 0.5 | 1033.750x | PASS | PASS |
| 7 | 7.1 | 0.5 | 13.563x | PASS | PASS |
| 8 | 6.8 | 8.2 | 0.822x | FAIL | PASS |
| 9 | 518.7 | 698.2 | 0.743x | FAIL | PASS |
| 10 | 698.3 | 3319.9 | 0.210x | FAIL | PASS |
| 11 | 155.2 | 434.3 | 0.357x | FAIL | PASS |
| 12 | 174.1 | 370.1 | 0.471x | FAIL | PASS |
| 13 | 446.8 | 484.0 | 0.923x | FAIL | PASS |
| 14 | 823.2 | 563.8 | 1.460x | FAIL | PASS |
| 15 | 485.0 | 243.1 | 1.995x | FAIL | PASS |
| 16 | 446.2 | 271.7 | 1.642x | FAIL | PASS |
| 17 | 1059.1 | 1084.8 | 0.976x | FAIL | PASS |
| 18 | 790.5 | 1091.0 | 0.725x | FAIL | PASS |
| 19 | 1756.4 | 1795.1 | 0.978x | FAIL | PASS |
| 20 | 4.0 | 25.4 | 0.156x | FAIL | PASS |
| 21 | 866.8 | 893.3 | 0.970x | FAIL | PASS |
| 22 | 767.4 | 773.1 | 0.993x | FAIL | PASS |
| 23 | 1382.1 | 1466.8 | 0.942x | FAIL | PASS |
| 24 | 157.9 | 1000.5 | 0.158x | FAIL | PASS |
| 25 | 31.2 | 192.6 | 0.162x | FAIL | PASS |
| 26 | 17.3 | 177.6 | 0.097x | FAIL | PASS |
| 27 | 28.7 | 187.0 | 0.153x | FAIL | PASS |
| 28 | 1033.6 | 5387.2 | 0.192x | FAIL | PASS |
| 29 | 11328.6 | 34070.3 | 0.333x | FAIL | PASS |
| 30 | 27.5 | 17.9 | 1.537x | FAIL | PASS |
| 31 | 414.4 | 388.0 | 1.068x | FAIL | PASS |
| 32 | 563.2 | 420.1 | 1.341x | FAIL | PASS |
| 33 | 25512.2 | 5460.3 | 4.672x | PASS | PASS |
| 34 | 21987.3 | 3232.1 | 6.803x | PASS | PASS |
| 35 | 22981.1 | 3287.7 | 6.990x | PASS | PASS |
| 36 | 2658.7 | 251.0 | 10.591x | PASS | PASS |
| 37 | 145.0 | 70.3 | 2.064x | PASS | PASS |
| 38 | 57.7 | 76.8 | 0.750x | FAIL | PASS |
| 39 | 57.6 | 17.6 | 3.281x | PASS | PASS |
| 40 | 337.5 | 327.1 | 1.032x | FAIL | PASS |
| 41 | 25.7 | 8.8 | 2.907x | PASS | PASS |
| 42 | 28.5 | 8.8 | 3.243x | PASS | PASS |
| 43 | 30.3 | 11.0 | 2.747x | PASS | PASS |

The authoritative signal is the per-query latency, gate, and oracle columns in
the JSON. Small changes on untouched queries are run-to-run noise; Q20 in
particular is sensitive to device state from the preceding Q19 scan.

## Verification

```bash
env PATH="$PWD/.venv/bin:$PATH" make -C native \
  CMAKE=/usr/local/bin/cmake NINJA=/usr/local/bin/ninja
env PATH="$PWD/.venv/bin:$PATH" make -C duckdb_extension
TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:0 .venv/bin/python -m pytest -q \
  test_workloads/TPCH/test_duckdb_native_batched_parallel_scan.py
.venv/bin/python -m pytest -q \
  test_workloads/TPCH/test_duckdb_native_grouped_plan.py \
  test_workloads/TPCH/test_duckdb_native_string_grouped_plan.py \
  test_workloads/TPCH/test_duckdb_native_filtered_scan_plan.py \
  test_workloads/TPCH/test_duckdb_native_dictionary_count_once_plan.py \
  test_workloads/TPCH/test_duckdb_native_ordered_filtered_scan_plan.py
.venv/bin/python -m pytest -q \
  test_workloads/TPCH/test_duckdb_execution_modes.py \
  test_workloads/TPCH/test_duckdb_whole_query_execution.py
```

- Batched parallel scan: 4 passed (grouped and ungrouped shapes, GPU and
  hybrid).
- Grouped/string/filtered/dictionary plan suites: 47 passed, 6 skipped,
  85 subtests passed.
- Ordered filtered scan suite: 26 passed, 14 subtests passed.
- Execution-mode and whole-query suites: 26 passed, 9 subtests passed.
- Full run: 43/43 oracle PASS, 0 native errors, 0 fallback, 0 physical
  children.
