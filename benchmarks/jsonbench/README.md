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

Dataset: 9,999,997 real Bluesky NDJSON documents (4.86 GB raw JSON).

| Metric / Query | DuckDB 1.3.0 (CPU) | TenzzaDB GPU (`mode=auto`) | Speedup / Ratio |
|---|---:|---:|---:|
| Load Time | 10.44 s | **5.82 s** | **1.79x faster load** |
| On-Disk Size | 5.020 GB | **1.055 GB** | **4.76x smaller** |
| Q1 (`GROUP BY $.commit.collection`) | 754.3 ms | **1.7 ms** (cold 42.3 ms) | **444x** |
| Q2 (`COUNT(DISTINCT $.did)` filtered) | 2,872.4 ms | **78.5 ms** (cold 222.0 ms) | **36.6x** |
| Q3 (`hour(TO_TIMESTAMP($.time_us/1e6))`) | 2,386.7 ms | **25.9 ms** (cold 72.0 ms) | **92.2x** |
| Q4 (`MIN($.time_us)` top-3 users) | 2,146.4 ms | **26.0 ms** (cold 33.7 ms) | **82.6x** |
| Q5 (`date_diff('milliseconds', MIN, MAX)` top-3) | 2,151.2 ms | **38.0 ms** (cold 32.8 ms) | **56.6x** |
| **5-Query Hot Total** | **10.31 s** | **0.17 s** | **60.6x** |

All 5 queries match DuckDB 1.3.0 Oracle row-for-row with 0 CPU fallbacks and 100% lossless JSON document reconstruction.
