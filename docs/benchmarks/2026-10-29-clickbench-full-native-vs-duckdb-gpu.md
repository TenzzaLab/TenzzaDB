# 2026-10-29 ClickBench full native vs DuckDB (GPU)

Raw report: `2026-10-29-clickbench-full-native-vs-duckdb-gpu.json`.

## Run

- Workload: `clickbench`
- Database: `/mnt/workspace/code/TQEX/test_workloads/TPCH/generate_data/clickbench-full.duckdb`
- Rows: 99,997,497
- Device: `cuda:0`, native mode: `tqex-gpu`
- DuckDB: `duckdb-1.3.0-cpu`, memory limit: `6GB`
- Warmups / runs: 2 / 3, threshold: 2.0x
- CPU threads: native DuckDB 8, baseline 8, oracle 8
- Timing scope: `sql_to_python_tuple_rows_with_warm_residency_reuse_and_materialization_excluding_one_time_setup_and_validation_status`
- Acceptance: True, passed: **6/43**

Command:

```bash
.venv/bin/python test_workloads/TPCH/benchmark_native_vs_duckdb.py \
  --database test_workloads/TPCH/generate_data/clickbench-full.duckdb \
  --device cuda:0 --native-mode tqex-gpu --queries all --acceptance \
  --results-json docs/benchmarks/2026-10-29-clickbench-full-native-vs-duckdb-gpu.json
```

## Per-query results

| Q | Status | Speedup | DuckDB ms | Native ms | Native scan ms | Native compute ms | Stage cache | Engine |
|---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | FAIL | 0.604 | 0.3 | 0.5 | 0.0 | 0.0 | miss | tqex |
| 2 | PASS | 2.112 | 5.2 | 2.5 | 0.0 | 1.9 | miss | tqex |
| 3 | FAIL | 1.731 | 32.1 | 18.5 | 0.0 | 18.4 | miss | tqex |
| 4 | PASS | 9.312 | 49.2 | 5.3 | 0.0 | 4.8 | miss | tqex |
| 5 | PASS | 10.229 | 428.7 | 41.9 | 0.0 | 41.3 | miss | tqex |
| 6 | FAIL | n/a | 479.2 | 13089.5 | 935.4 | 10957.0 | miss | tqex |
| 7 | PASS | 16.544 | 9.3 | 0.6 | 0.0 | 0.0 | miss | tqex |
| 8 | FAIL | 0.038 | 8.4 | 220.9 | 0.0 | 0.0 | miss | tqex |
| 9 | FAIL | 0.390 | 529.4 | 1358.0 | 0.0 | 0.0 | miss | tqex |
| 10 | FAIL | 0.143 | 672.3 | 4710.2 | 0.0 | 0.0 | miss | tqex |
| 11 | FAIL | 0.066 | 162.4 | 2457.1 | 0.0 | 0.0 | miss | tqex |
| 12 | FAIL | 0.066 | 177.6 | 2673.3 | 0.0 | 0.0 | miss | tqex |
| 13 | FAIL | 0.132 | 456.0 | 3448.5 | 0.0 | 0.0 | miss | tqex |
| 14 | FAIL | 0.215 | 858.4 | 3988.8 | 0.0 | 0.0 | miss | tqex |
| 15 | FAIL | 0.056 | 474.0 | 8416.2 | 0.0 | 0.0 | miss | tqex |
| 16 | FAIL | 0.702 | 455.4 | 649.1 | 0.0 | 0.0 | miss | tqex |
| 17 | FAIL | 0.088 | 1050.3 | 11889.9 | 0.0 | 0.0 | miss | tqex |
| 18 | FAIL | 0.067 | 785.4 | 11732.5 | 0.0 | 0.0 | miss | tqex |
| 19 | FAIL | 0.185 | 1852.4 | 10001.0 | 0.0 | 0.0 | miss | tqex |
| 20 | FAIL | 0.015 | 5.1 | 344.1 | 0.0 | 0.0 | miss | tqex |
| 21 | FAIL | n/a | 844.9 | 12170.0 | 3432.6 | 7070.5 | miss | tqex |
| 22 | FAIL | 0.052 | 688.3 | 13253.7 | 0.0 | 0.0 | miss | tqex |
| 23 | FAIL | 0.049 | 1386.6 | 28044.2 | 0.0 | 0.0 | miss | tqex |
| 24 | FAIL | 0.014 | 143.9 | 9937.3 | 0.0 | 0.0 | miss | tqex |
| 25 | FAIL | 0.012 | 31.0 | 2587.7 | 0.0 | 0.0 | miss | tqex |
| 26 | FAIL | 0.006 | 17.4 | 2744.1 | 0.0 | 0.0 | miss | tqex |
| 27 | FAIL | 0.005 | 30.4 | 6604.5 | 0.0 | 0.0 | miss | tqex |
| 28 | FAIL | 0.056 | 990.6 | 17727.5 | 0.0 | 0.0 | miss | tqex |
| 29 | FAIL | 0.298 | 11610.4 | 38901.5 | 0.0 | 0.0 | miss | tqex |
| 30 | FAIL | 1.059 | 28.8 | 27.2 | 0.0 | 22.1 | miss | tqex |
| 31 | FAIL | 0.011 | 420.8 | 37560.5 | 0.0 | 0.0 | miss | tqex |
| 32 | FAIL | 0.012 | 524.7 | 42012.9 | 0.0 | 0.0 | miss | tqex |
| 33 | PASS | 3.709 | 28043.9 | 7561.1 | 0.0 | 0.0 | miss | tqex |
| 34 | FAIL | 0.664 | 24548.8 | 36986.1 | 0.0 | 0.0 | miss | tqex |
| 35 | FAIL | 0.641 | 24151.5 | 37678.4 | 0.0 | 0.0 | miss | tqex |
| 36 | PASS | 5.123 | 2764.3 | 539.6 | 0.0 | 0.0 | miss | tqex |
| 37 | FAIL | 0.021 | 156.6 | 7322.2 | 0.0 | 0.0 | miss | tqex |
| 38 | FAIL | 0.009 | 64.0 | 7333.9 | 0.0 | 0.0 | miss | tqex |
| 39 | FAIL | 0.008 | 60.2 | 7818.6 | 0.0 | 0.0 | miss | tqex |
| 40 | FAIL | 0.021 | 367.4 | 17778.9 | 0.0 | 0.0 | miss | tqex |
| 41 | FAIL | 0.020 | 26.9 | 1313.8 | 0.0 | 0.0 | miss | tqex |
| 42 | FAIL | 0.024 | 36.9 | 1540.4 | 0.0 | 0.0 | miss | tqex |
| 43 | FAIL | 0.029 | 32.5 | 1130.0 | 0.0 | 0.0 | miss | tqex |

## Worst queries (by speedup)

- Q27: 0.005x (DuckDB 30.4 ms, native 6604.5 ms)
- Q26: 0.006x (DuckDB 17.4 ms, native 2744.1 ms)
- Q39: 0.008x (DuckDB 60.2 ms, native 7818.6 ms)
- Q38: 0.009x (DuckDB 64.0 ms, native 7333.9 ms)
- Q31: 0.011x (DuckDB 420.8 ms, native 37560.5 ms)
- Q25: 0.012x (DuckDB 31.0 ms, native 2587.7 ms)
- Q32: 0.012x (DuckDB 524.7 ms, native 42012.9 ms)
- Q24: 0.014x (DuckDB 143.9 ms, native 9937.3 ms)
- Q20: 0.015x (DuckDB 5.1 ms, native 344.1 ms)
- Q41: 0.020x (DuckDB 26.9 ms, native 1313.8 ms)
- Q40: 0.021x (DuckDB 367.4 ms, native 17778.9 ms)
- Q37: 0.021x (DuckDB 156.6 ms, native 7322.2 ms)
- Q42: 0.024x (DuckDB 36.9 ms, native 1540.4 ms)
- Q43: 0.029x (DuckDB 32.5 ms, native 1130.0 ms)
- Q8: 0.038x (DuckDB 8.4 ms, native 220.9 ms)

## Notes

- `speedup = n/a` means the native timed sample was rejected by the pure-GPU residency gate, not that the query was correct-but-slow. Q6 reported a 2.64 GB aggregate-batch cache miss; Q21 reported non-resident scan time.
- Only 6 of 43 queries pass the 2.0x gate at full scale. The 1M run is not a proxy: high-cardinality grouping and filtered scans behave differently at 100M rows.
- Native per-phase counters are populated only for some plan shapes; many grouped plans report zero scan/compute instrumentation.
