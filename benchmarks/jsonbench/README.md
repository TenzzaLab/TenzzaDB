# TenzzaDB JSONBench (ClickBench / JSON)

Drop-in runner for the official [ClickHouse/ClickBench `json`](https://github.com/ClickHouse/ClickBench/tree/main/json) benchmark (Bluesky NDJSON) using TenzzaDB's native lossless semi-structured `.tzdb` JSON columnar format and GPU resident execution.

## Benchmark Compliance

- **Official DDL (`create.sql`)**: single logical JSON column `CREATE TABLE bluesky (j JSON);`
- **Lossless retention (`retains_structure: "yes"`)**: dynamically shreds frequent scalar paths into compressed `.tzdb` subcolumns while storing all remaining/nested/heterogeneous keys in a remainder column for 100% lossless full-document reconstruction on `SELECT j`.
- **Untuned (`tuned: "no"`)**: default `emit_agg_stats=false`, `tqex_execution_cache=false`, zero hardcoded dataset/column names, zero query caching.
- **Official DuckDB-dialect queries (`queries.sql`)**: verbatim 5 queries from `ClickHouse/ClickBench/main/json/duckdb/queries.sql`.

## Quick Start

```bash
# Run against a single uncompressed NDJSON file or a directory/glob of .json.gz shards
./benchmarks/jsonbench/benchmark.sh \
  --input /path/to/bluesky.json \
  --work-dir /tmp/jsonbench_run \
  --mode auto \
  --device cuda:0 \
  --verify-oracle \
  --output-json /tmp/jsonbench_run/results.json
```

Useful flags:
- `--skip-load`: reuse existing `bluesky.duckdb` + `bluesky.tzdb` in `--work-dir`.
- `--verify-oracle`: build and run DuckDB CPU Oracle for exact row-by-row parity verification.
- `--verify-lossless-sample N`: reconstruct `N` documents via `SELECT j` and verify valid JSON (default `200`).
- `--runs N`: number of runs per query (default `3`, matching ClickBench cold + 2 hot runs).

## Reference Results (10M Real Bluesky NDJSON on 1x NVIDIA V100 32GB)

Dataset: 9,999,997 real Bluesky NDJSON documents (4.86 GB raw JSON). All timings reported from official `benchmarks/jsonbench/run.py --mode auto --runs 3 --verify-oracle` (best of 2 hot runs; cold = run 1).

| Metric / Query | DuckDB 1.3.0 (CPU) | TenzzaDB GPU (`mode=auto`) | Speedup / Ratio |
|---|---:|---:|---:|
| Load Time | 10.44 s | **5.82 s** | **1.79x faster load** |
| On-Disk Size | 5.020 GB | **1.055 GB** | **4.76x smaller** |
| Q1 (`GROUP BY $.commit.collection`) | 641.0 ms | **2.48 ms** (cold 22.2 ms) | **258x** |
| Q2 (`COUNT(DISTINCT $.did)` filtered) | 2,821.0 ms | **12.03 ms** (cold 84.2 ms) | **235x** |
| Q3 (`hour(TO_TIMESTAMP($.time_us/1e6))`) | 2,494.1 ms | **5.38 ms** (cold 26.4 ms) | **463x** |
| Q4 (`MIN($.time_us)` top-3 users) | 1,752.7 ms | **5.18 ms** (cold 9.6 ms) | **338x** |
| Q5 (`date_diff('milliseconds', MIN, MAX)` top-3) | 1,753.2 ms | **6.30 ms** (cold 8.3 ms) | **278x** |
| **5-Query Hot Total (Best of Hot Runs)** | **9,462.0 ms** | **31.37 ms** (cold 150.7 ms) | **302x** |

All 5 queries match DuckDB 1.3.0 Oracle row-for-row with 0 CPU fallbacks and 100% lossless JSON document reconstruction.
