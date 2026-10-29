# 2026-10-29 ClickBench full: pushed filters and parallel scan

Targeted follow-up to `2026-10-29-clickbench-full-native-vs-duckdb-gpu.md`.
Only the previously slow queries were re-run; the raw report is
`2026-10-29-clickbench-full-pushdown-parallel-scan-v3.json`.

## Run

- Workload: `clickbench`
- Database: `/mnt/workspace/code/TQEX/test_workloads/TPCH/generate_data/clickbench-full.duckdb`
- Rows: 99,997,497
- Device: `cuda:0`, native mode: `tqex-gpu`
- DuckDB: `duckdb-1.3.0-cpu`, memory limit: `6GB`
- Warmups / runs: 2 / 3, threshold: 2.0x
- CPU threads: native DuckDB 8, baseline 8, oracle 8

Command:

```bash
.venv/bin/python test_workloads/TPCH/benchmark_native_vs_duckdb.py \
  --database test_workloads/TPCH/generate_data/clickbench-full.duckdb \
  --device cuda:0 --native-mode tqex-gpu \
  --queries 8,9,10,11,12,13,14,15,20,21,22,23,24,25,26,27,28,31,32,37,38,39,40,41,42,43 \
  --warmups 2 --runs 3 \
  --results-json docs/benchmarks/2026-10-29-clickbench-full-pushdown-parallel-scan-v3.json
```

## Changes

1. **Pushed predicates stay on the scan.** `CopyNativeScanFilters()` re-keys
   `LogicalGet::table_filters` from absolute table column ids to scan
   `column_ids` positions and keeps the set on `NativeScanSpec`. DuckDB prunes
   row groups and drops non-matching rows before TQEX materializes projected
   columns. The native filter program still re-applies the same predicate to
   surviving rows.
2. **Pushdown starts at full scale.** Predicates are handed to the scan only
   at 10M rows or more; ClickBench 1M and TPC-H SF1 keep the resident replay
   path.
3. **Resident replay is disabled only for pushed scans.** The replay caches
   store full input rows and key out predicate constants, so a filtered batch
   must never be replayed under different predicates. Grouped/ungrouped/
   ordered/joined/stage caches and shared per-column dictionaries are bypassed
   when pushdown is active.
4. **Filter-only VARCHAR payloads are dropped.** When a pushed string
   predicate is already executed by the table scan and its column has no other
   consumer, TQEX no longer copies that column to host/GPU.
5. **Parallel table scan for commutative aggregates.** `ParallelChunkScan`
   fans DuckDB's table function out over up to eight local states while the
   morsel and GPU work stay on the calling thread.
6. **Serial guards for non-commutative paths.** Floating-point aggregates
   (AVG/SUM over FLOAT/DOUBLE) keep the serial scan because parallel batch
   order changes accumulation bits. Unfiltered VARCHAR group keys also stay
   serial: the resident raw-string encoder's all-selected fast path is
   discovery-order sensitive. Filtered string-key grouping uses the selection
   path and remains parallel and exact.

## Per-query results

| Q | DuckDB ms | Before native ms | After native ms | Improvement | Oracle |
|---:|---:|---:|---:|---:|---|
| 8 | 6.5 | 220.9 | 200.5 | 1.1x | PASS |
| 9 | 513.5 | 1358.0 | 1128.2 | 1.2x | PASS |
| 10 | 673.5 | 4710.2 | 4690.6 | 1.0x | PASS |
| 11 | 160.9 | 2457.1 | 1395.5 | 1.8x | PASS |
| 12 | 185.3 | 2673.3 | 1336.8 | 2.0x | PASS |
| 13 | 452.0 | 3448.5 | 1473.2 | 2.3x | PASS |
| 14 | 809.3 | 3988.8 | 1536.6 | 2.6x | PASS |
| 15 | 472.7 | 8416.2 | 3951.6 | 2.1x | PASS |
| 20 | 3.6 | 344.1 | 24.1 | 14.3x | PASS |
| 21 | 875.9 | 12170.0 | 908.7 | 13.4x | PASS |
| 22 | 762.0 | 13253.7 | 796.3 | 16.6x | PASS |
| 23 | 1413.7 | 28044.2 | 1556.1 | 18.0x | PASS |
| 24 | 157.8 | 9937.3 | 1007.5 | 9.9x | PASS |
| 25 | 32.3 | 2587.7 | 1013.2 | 2.6x | PASS |
| 26 | 17.5 | 2744.1 | 761.5 | 3.6x | PASS |
| 27 | 31.7 | 6604.5 | 4342.4 | 1.5x | PASS |
| 28 | 984.8 | 17727.5 | 16238.4 | 1.1x | PASS |
| 31 | 472.2 | 37560.5 | 5809.8 | 6.5x | PASS |
| 32 | 541.8 | 42012.9 | 5762.0 | 7.3x | PASS |
| 37 | 29.0 | 7322.2 | 249.8 | 29.3x | PASS |
| 38 | 12.7 | 7333.9 | 110.5 | 66.3x | PASS |
| 39 | 8.7 | 7818.6 | 82.0 | 95.3x | PASS |
| 40 | 54.9 | 17778.9 | 336.9 | 52.8x | PASS |
| 41 | 2.9 | 1313.8 | 10.7 | 123.1x | PASS |
| 42 | 4.2 | 1540.4 | 11.3 | 136.2x | PASS |
| 43 | 7.6 | 1130.0 | 45.1 | 25.0x | PASS |

All 26 targeted queries are oracle-correct, run on `tqex`, report zero
physical children and zero CPU fallbacks. The DuckDB 2.0x gate is still unmet
for most rows; the table measures the improvement over the original full run,
not a new pass count.

## Remaining bottlenecks

- **Q6**: `COUNT(DISTINCT SearchPhrase)` is compute-bound at about 14 s and
  still uses the aggregate-batch path rather than the scan.
- **Q17/Q18/Q19**: unfiltered VARCHAR composite grouping stays serial because
  of the encoder ordering guard; 9-12 s remains.
- **Q28**: serial because of floating-point AVG; 16.2 s is only 1.1x better
  than the original run.
- **Q34/Q35**: unfiltered VARCHAR grouping by URL is serial; 34-37 s remains.
- **Q27**: multi-key ordered top-N still uses the bounded sort fallback.
