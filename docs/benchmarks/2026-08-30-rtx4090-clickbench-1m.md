# RTX4090 ClickBench 1M Baseline — 2026-08-30

## Environment

- GPU: NVIDIA GeForce RTX 4090, compute capability 8.9, 24,564 MiB
- Driver: 610.47
- Python: 3.12.3
- PyTorch: 2.11.0+cu130
- DuckDB Python and extension ABI: 1.3.0
- Dataset: first 1,000,000 CSV records streamed from the official ClickBench CSV gzip
- CSV bytes: 779,156,644; fields per record: 105
- TQEX reported data size: 794,508,127 bytes

Generated CSV and database/storage artifacts are ignored and are not repository inputs.

## Correctness

The final run forced the native backend with `TQEX_REQUIRE_LIBTORCH=1` and compared all 43 queries with a DuckDB oracle:

```bash
TQEX_REQUIRE_LIBTORCH=1 .venv/bin/python test_workloads/TPCH/verify_clickbench.py \
  --device cuda:0 --queries all --database CLICKBENCH_1M \
  --hits-csv test_workloads/TPCH/generate_data/hits-small-1000000.csv \
  --oracle-db test_workloads/TPCH/generate_data/clickbench-small-1000000.duckdb
```

Result: `43 PASS / 0 MISMATCH / 0 FAIL` in 16.9 seconds.
The per-query machine-readable result is stored in
`docs/benchmarks/clickbench-1m-verification.json`.

Several queries have under-specified ordering at a `LIMIT`/`OFFSET` boundary. The verifier executes the original ClickBench SQL in both engines. When direct row comparison differs only at a tie, it checks that every TQEX row belongs to the complete oracle result and that the full `ORDER BY` metric window matches; Q25 separately checks the boundary `EventTime` candidate set. The benchmark and verifier therefore use the same TQEX plan.

## TQEX Hot-Run Baseline

The benchmark ran all 43 original queries three times. Query timing includes planning, execution, and result materialization. Per-query GPU residency setup is reported separately in debug mode and is excluded from the hot timing, matching a pinned-data comparison mode.

| Metric | Result |
|---|---:|
| Sum, run 1 | 1.383041 s |
| Sum, run 2 | 0.298371 s |
| Sum, run 3 | 0.287469 s |
| Sum of best warm run per query | 0.282982 s |
| Median best-warm query | 2.563 ms |
| Geometric mean best-warm query | 3.171 ms |
| Peak CUDA allocated | 8,724,727,296 bytes |
| Peak CUDA reserved | 9,812,574,208 bytes |

LibTorch dispatcher operators now cover mask/index/gather, grouped numeric reductions, overflow-safe grouped count-distinct, and string MIN/MAX representative selection. Q29 additionally caches the deterministic Referer-to-domain dictionary inside one query residency: its warm runtime fell from roughly 111 ms to 12 ms. The original pre-optimization best-warm total was 0.539667 s.

## DuckDB Native Integration Slice

The extension now registers a per-connection optimizer/finalize hook and a physical handoff boundary. A strict first native slice replaces a single, unfiltered, non-distinct fixed-width `AVG` root with `TQEX_NATIVE_AVG`: DuckDB still performs the base-table scan and plain projection, while the aggregate executes through a versioned streaming C ABI in `libtqex_libtorch.so`. The C ABI keeps float64 sum/count state on the selected device and consumes bounded 8 MiB host batches instead of materializing the full input column. Unsupported shapes and unavailable backends retain the original DuckDB CPU root at prepare time. Repeated prepared execution, NULL/empty input, all four fixed-width input types, missing-library fallback, non-repository working-directory discovery, multi-chunk input, and CUDA execution were verified on the RTX4090.

This slice is architectural evidence, not part of the 43-query TQEX timing above. The full ClickBench result still uses the Python plan orchestrator with LibTorch-backed tensor primitives; most operators have not yet moved into DuckDB-native C++ execution.

## DuckDB CPU Reference

DuckDB 1.3.0 ran against the same persisted 1M oracle database with 32 threads and `execute(...).fetchall()` inside each timed interval.

| Metric | Result |
|---|---:|
| Sum, run 1 | 0.356090 s |
| Sum, run 2 | 0.354686 s |
| Sum, run 3 | 0.334332 s |
| Sum of best warm run per query | 0.329749 s |
| Median best-warm query | 3.989 ms |
| Geometric mean best-warm query | 3.666 ms |

TQEX is 1.17× faster than DuckDB by the sum-of-best-warm metric on this 1M setup, and also has a lower median and geometric mean.

## ClickHouse Reference

ClickHouse 26.7.5.10 (official build) was downloaded as the fixed-version `clickhouse-common-static` tarball from `packages.clickhouse.com` and verified with its adjacent SHA512 file. The run used the official ClickBench `clickhouse/create.sql` MergeTree definition, the same 1M CSV, and one `clickhouse local` process for all three sweeps. Load time was 1.946 seconds and active parts occupied 123,991,320 bytes.

| Metric | Result |
|---|---:|
| Sum, run 1 | 0.568 s |
| Sum, run 2 | 0.408 s |
| Sum, run 3 | 0.362 s |
| Sum of best warm run per query | 0.351 s |
| Median best-warm query | 6.000 ms |
| Geometric mean best-warm query | 5.978 ms |

TQEX is 1.24× faster than this ClickHouse reference by sum of best warm query times. The ClickHouse `--time` output has millisecond precision, so the ratio should not be over-interpreted beyond that precision.

## Sirius Reference

Sirius was built from the official `dev` branch at commit
`a57441bdf64c5635b2362bc357d6f19ca1bb8a67`, including its pinned DuckDB
submodule at `3ff87f1ec7282ef44727e0e1d84237e88dd9a7b5` (DuckDB 1.5.5). The official
Pixi `cuda12` environment and Sirius ClickBench schema/query adapter were used.
The same 1M CSV was loaded into a DuckDB-native `hits` table in 2.87 seconds;
the database file occupied 199,766,016 bytes.

For the hot comparison, all columns were pinned once with
`CALL pin_table(format = 'duckdb', name = 'hits', tier = 'gpu')`; pinning was
completed before timing. The 43 official Sirius ClickBench queries then ran
three times in one DuckDB process. Sirius's default transparent-execution
semantics were retained, including DuckDB CPU fallback for unsupported or
failed GPU queries.

| Metric | Result |
|---|---:|
| Sum, run 1 | 0.942 s |
| Sum, run 2 | 0.700 s |
| Sum, run 3 | 0.702 s |
| Sum of best warm run per query | 0.674 s |
| Median best-warm query | 10.000 ms |
| Geometric mean best-warm query | 9.719 ms |

A separate audit set `enable_duckdb_fallback = false`, so successful queries
could not silently execute on DuckDB CPU. It proved genuine GPU completion for
39/43 queries. Q5 and Q6 were rejected because ungrouped distinct aggregates
are unsupported; Q29 failed in Jitify CUDA initialization; Q30 failed while
materializing an expression-evaluation result. With fallback enabled, those
four queries accounted for 0.121 seconds of the best-warm sum; the other 39
queries accounted for 0.553 seconds.

TQEX is 2.38× faster than the complete Sirius transparent-execution result by
sum of best warm query times. This is a hot/pinned 1M-row result, not a claim
about cold storage scans or larger-than-memory execution. DuckDB shell timings
have millisecond precision, so the ratio should be interpreted at that
resolution.

## Competitive Summary

| Engine | Execution mode | Best-warm sum | TQEX speedup |
|---|---|---:|---:|
| TQEX | plan-aware GPU residency | 0.282982 s | 1.00× |
| DuckDB 1.3.0 | CPU, 32 threads | 0.329749 s | 1.17× |
| ClickHouse 26.7.5.10 | MergeTree CPU | 0.351 s | 1.24× |
| Sirius `a57441b` | pinned GPU plus four DuckDB fallbacks | 0.674 s | 2.38× |

All four rows use the same leading 1,000,000 official ClickBench records and
the same 43-query workload. Residency/pinning and load preparation are excluded
from the hot timings; the execution-mode column identifies the remaining
architectural differences.
