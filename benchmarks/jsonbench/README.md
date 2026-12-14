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
- `--drop-caches`: run `sync && echo 3 | sudo tee /proc/sys/vm/drop_caches` before each query for official cold OS-cache runs.
- `--machine STR` / `--dataset-size N`: populate official ClickBench JSON submission metadata.

## Reference Results (10M Real Bluesky NDJSON on 1x NVIDIA V100 32GB)

Dataset: 9,999,997 real Bluesky NDJSON documents (4.86 GB raw JSON). All timings reported from official `benchmarks/jsonbench/run.py --mode auto --runs 3 --verify-oracle` (best of 2 hot runs; cold = run 1).

| Metric / Query | DuckDB 1.3.0 (CPU) | TenzzaDB GPU (`mode=auto`) | Speedup / Ratio |
|---|---:|---:|---:|
| Load Time | 10.44 s | **5.82 s** | **1.79x faster load** |
| On-Disk Size | 5.020 GB | **1.055 GB** | **4.76x smaller** |
| Q1 (`GROUP BY $.commit.collection`) | 688.4 ms | **1.74 ms** (cold 38.7 ms) | **396x** |
| Q2 (`COUNT(DISTINCT $.did)` filtered) | 2,706.6 ms | **12.41 ms** (cold 125.0 ms) | **218x** |
| Q3 (`hour(TO_TIMESTAMP($.time_us/1e6))`) | 2,344.4 ms | **4.19 ms** (cold 30.7 ms) | **560x** |
| Q4 (`MIN($.time_us)` top-3 users) | 1,789.8 ms | **5.21 ms** (cold 14.9 ms) | **344x** |
| Q5 (`date_diff('milliseconds', MIN, MAX)` top-3) | 1,898.8 ms | **6.00 ms** (cold 6.6 ms) | **316x** |
| **5-Query Hot Total (Best of Hot Runs)** | **9,428.0 ms** | **29.54 ms** (cold 215.9 ms) | **319x** |

## 100M Scale Verification (99,999,970 Rows, 832 Row Groups, 1x NVIDIA V100 32GB)

| Metric / Query | TenzzaDB GPU (`mode=auto`) | TenzzaDB GPU (`mode=tqex-gpu` strict) |
|---|---:|---:|
| Load Time (32 threads) | **37.28 s** | **37.28 s** |
| On-Disk Size (`.tzdb` + `.duckdb`) | **10.621 GB** | **10.621 GB** |
| Q1 | **2.02 ms** | **4.35 ms** |
| Q2 | **118.37 ms** | **108.75 ms** |
| Q3 | **17.35 ms** | **14.18 ms** |
| Q4 | **50.91 ms** | **42.38 ms** |
| Q5 | **48.62 ms** | **50.41 ms** |
| **5-Query Hot Total (Best of Hot Runs)** | **237.28 ms** | **220.07 ms** |

## Official Cloud GPU Submission Runbook (10M / 100M / 1B)

On an AWS `us-east-1` GPU instance (e.g., `g5.8xlarge` / `g6.8xlarge` for 10M+100M, or `A100-80GB` / `H100-80GB` with >= 1 TB NVMe for 1B), download official shards directly from S3 at GB/s and run with `--drop-caches`:

```bash
# 100M official shards (files 0001..0100; ~13.5 GB compressed)
mkdir -p ~/data/bluesky_100m
seq -f "https://clickhouse-public-datasets.s3.amazonaws.com/bluesky/file_%04g.json.gz" 1 100 | \
  xargs -P 16 -I {} curl -sS -O --output-dir ~/data/bluesky_100m {}

# Run full official JSONBench ingest + 3x query benchmark with OS drop_caches
./benchmarks/jsonbench/benchmark.sh \
  --input ~/data/bluesky_100m \
  --work-dir /nvme/tenzzadb_100m \
  --mode auto \
  --device cuda:0 \
  --runs 3 \
  --drop-caches \
  --dataset-size 100000000 \
  --machine "g5.8xlarge, 1000gib gp3" \
  --output-json /nvme/tenzzadb_100m/results_100m.json
```

All 5 queries match DuckDB 1.3.0 Oracle row-for-row with 0 CPU fallbacks and 100% lossless JSON document reconstruction.
