# Benchmarks & Multi-Workload Verification

TQEX validates correctness and performance across **four complementary workloads** — not a single benchmark — with DuckDB 1.3.0 serving as an independent SQL oracle and every DuckDB connection observing the repository's 8-core CPU cap (`cpu_threads <= 8`, enforced by `test/test_cpu_thread_contract.py`).

---

## 1. Multi-Workload Verification Matrix

### 1.1 Random Schema & Random SQL Differential Fuzzer (`test/test_random_sql_fuzz.py`)

To prove general SQL correctness independent of any benchmark schema, `test/test_random_sql_fuzz.py` generates synthetic tables with randomized non-benchmark table and column identifiers, mixed types (`SMALLINT`, `INTEGER`, `BIGINT`, `DATE`, `TIMESTAMP`, `VARCHAR` with ASCII, multi-byte UTF-8, URLs, empty strings, and NULLs), and randomized SQL queries spanning all major operator families. Every result is verified against DuckDB 1.3.0 through the shared 3-stage tie-aware SQL oracle (`benchmarks/clickbench/verify_oracle.py`):

```bash
# Deterministic CPU CI mode (require_native=True, zero silent fallback)
.venv/bin/python -m pytest -q test/test_random_sql_fuzz.py

# GPU local mode (exercises >=6 distinct fused GPU operator families incl. 200K+ resident tables)
TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:0 .venv/bin/python -m pytest -q test/test_random_sql_fuzz.py
```

### 1.2 Ad-Hoc Parquet / DuckDB SQL CLI Journey (`test/test_sql_cli.py`)

Verifies the real external user workflow end-to-end: writing a fresh arbitrary `events.parquet` file, loading it into DuckDB, running `tqex sql --mode tqex-gpu --device cuda:0 --read-only --require-native --show-status`, and checking exact DuckDB parity, `kernel_tier == "fused"`, `operator_family`, zero self-wipe, zero prepared-statement leaks, and all 4 CLI failure/recovery states:

```bash
TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:0 .venv/bin/python -m pytest -q test/test_sql_cli.py
```

### 1.3 TPC-H SF1 (22 / 22 Queries, `test_workloads/tpch/`)

TQEX executes all 22 canonical TPC-H queries through AST-driven join-aggregate lowerers and composable multi-hash `STAGE_GRAPH` pipelines (zero table/column/literal hardcoding):

```bash
# Generate canonical TPC-H SF1 data using pinned DuckDB 1.3.0
.venv/bin/python -m test_workloads.tpch.prepare_tpch \
  --scale-factor 1 \
  --database /tmp/tpch-sf1.duckdb

# Verify all 22 queries on GPU with require-native (0 oracle mismatches, 0 fallbacks, 0 children)
.venv/bin/python -m test_workloads.tpch.verify_tpch \
  --database /tmp/tpch-sf1.duckdb \
  --mode tqex-gpu \
  --device cuda:0 \
  --require-native \
  --queries all

# Run TPC-H harness & AST-driven join generality unit tests
.venv/bin/python -m pytest -q test_workloads/tpch/test_tpch_harness.py test_workloads/tpch/test_q19_native_plan.py
```

Verified SF1 dual-mode correctness matrix ([2026-09-01-tpch-sf1-dual-mode-native-support.json](benchmarks/2026-09-01-tpch-sf1-dual-mode-native-support.json)): **22/22 PASS** in both `tqex-gpu` and `tqex-hybrid`, 0 oracle mismatches, 0 fallbacks, 0 DuckDB physical children. Bounded SF0.01 native CPU verification also runs continuously in CI.

### 1.4 ClickBench 100M Official Suite & `ClickBench/random/` vs ClickHouse (`benchmarks/clickbench/`)

The repository ships a complete drop-in `ClickHouse/ClickBench`-compatible benchmark suite under [`benchmarks/clickbench/`](../benchmarks/clickbench/README.md) (`benchmark.sh`, `install`, `create.sql`, `load.sql`, `load`, `start`, `stop`, `check`, `query`, `data-size`, `server.py`, `queries.sql`, `template.json`), with:

- **True `"tuned": "no"`**: Zero custom `TQEX_*` capacity tuning environment variables; full-scale defaults are built into the engine.
- **3-stage tie-aware SQL oracle (`benchmarks/clickbench/verify_oracle.py`)**: Exact comparison for deterministic queries, bounded tie-boundary validation for Top-N queries, and schema validation against upstream `ClickBench/validate-results.py`.
- **`ClickBench/random/` vs ClickHouse widening harness (`benchmarks/clickbench/run_random_vs_clickhouse.py`)**: Implements the exact upstream `ClickBench/random/lib/{metrics,production,validate,driver}.py` scoring and widening formulas (`widening = random_gap / standard_gap`, Challenger gate `<= 10.0x`, Production gate `<= 2.0x`) with 4 concurrent `./query` workers (`RANDOM_PARALLEL_QUERIES=4`).

```bash
# Run bounded ClickBench suite smoke + oracle false-positive + 4-way concurrency tests
make bench-clickbench

# Run direct ClickBench 43-query verification against a local DuckDB file
make bench-clickbench DB=test_workloads/clickbench/generate_data/clickbench-small-1000000.duckdb MODE=tqex-gpu DEVICE=cuda:0
```

See [`benchmarks/clickbench/README.md`](../benchmarks/clickbench/README.md) for full `benchmark.sh`, `verify_oracle.py`, and `run_random_vs_clickhouse.py` commands.

---

## 2. ClickBench 100M Verified Baseline Results

The [2026-12-06 ClickBench 100M GPU SOTA Hot Run Report](benchmarks/2026-12-06-clickbench-100m-gpu-sota-hot-run.md) records the verified 99,997,497-row baseline (per-query fresh process restart, 3 tries/query, `Hot = min(try2, try3)`, 3-stage tie-aware DuckDB SQL oracle, 0 query-result cache hits, 0 CPU fallbacks, 0 DuckDB physical children, `43/43 FAST_ONLY` without loading LibTorch):

| System / Hardware | Total Hot (s) | Shifted Geomean (ms) | Oracle & Execution Integrity |
|---|---:|---:|---|
| **TQEX `tqex-gpu` (Local RTX 4090 24 GB, per-query restart)** | **0.225 s** | **4.27 ms** | 43/43 PASS, 43/43 `FAST_ONLY`, 0 fallbacks |
| **TQEX `tqex-gpu` (Local RTX 4090 24 GB, persistent server)** | **0.258 s** | **4.97 ms** | 43/43 PASS, 43/43 `FAST_ONLY`, 0 OOM |
| **TQEX `tqex-gpu` (Colab A100-SXM4-80GB, per-query restart)** | **0.308 s** | **5.56 ms** | 43/43 PASS, 43/43 `FAST_ONLY`, 0 fallbacks |
| ClickBench Overall #1 (`intent-gizmosql`, 192-vCPU `c8g.metal-48xl`) | 0.519 s | 8.55 ms | Upstream leaderboard reference |
| SiriusDB (`lambda-GH200`, NVIDIA GH200) | 1.075 s | 14.21 ms | Upstream leaderboard reference |
| SiriusDB (`p5.4xlarge`, NVIDIA H100) | 1.499 s | 18.78 ms | Upstream leaderboard reference |

Post-refactor official-protocol 100M runs (`local-rtx4090-24gb.json`, `colab-a100-*.json`) and the head-to-head `ClickBench/random/` vs ClickHouse report (`random-vs-clickhouse-local-rtx4090.json`) are stored under `benchmarks/clickbench/results/<YYYYMMDD>/` and synced into this table once finalized.

---

## 3. Reporting Rules & Measurement Integrity

Every benchmark report in this repository follows strict reproducibility rules:

1. **Hardware, OS, and dataset provenance**: Always record exact GPU model/VRAM, CPU/RAM, driver/CUDA or ROCm version, DuckDB version (`1.3.0`), row count, and whether OS page cache drops (`drop_caches`) were permitted in the test environment.
2. **Whole-query integrity**: Always record `requested_mode`, `selected_engine`, `kernel_tier`, `operator_family`, `support_code`, `native_physical_children`, and `cpu_fallback_executions`. Never combine partial DuckDB operator execution with TQEX timings.
3. **Full result serialization**: Official ClickBench timings measure end-to-end query execution **including fetching and serializing every returned row** (zero output suppression).
4. **Independent oracle**: Correctness verification uses a separate DuckDB connection (`verify_oracle.py`) and never reuses oracle execution as a zero-cost timing sample.
5. **Resource caps**: Local verification and DuckDB comparison runners enforce the 8-core CPU cap (`cpu_threads <= 8`), while `benchmarks/clickbench/server.py` sizes DuckDB `memory_limit` automatically to ~75% of host physical RAM (minimum `6GB`, integer `GB`) with a local spill directory so concurrent `ClickBench/random/` fallback queries never OOM.

---

## 4. Artifact Index & Archive Layout

- **Current ClickBench 100M & ROCm engineering reports**:
  - [2026-12-06 ClickBench 100M GPU SOTA Hot Run](benchmarks/2026-12-06-clickbench-100m-gpu-sota-hot-run.md) ([JSON](benchmarks/2026-12-06-clickbench-100m-gpu-sota-hot-run.json))
  - [2026-12-05 ClickBench TileLang SOTA](benchmarks/2026-12-05-clickbench-tilelang-sota.md)
  - [2026-11-18 ROCm First Execution & Build Guide](benchmarks/2026-11-18-clickbench-rocm-first-execution.md)
  - [2026-11-15 Batched Parallel Scan Follow-Up](benchmarks/2026-11-15-clickbench-batched-parallel-scan.md)
- **Schema-versioned JSON artifacts (`docs/benchmarks/*.json`)**: All 29 top-level JSON files in `docs/benchmarks/` conform to `schema_version >= 1` (enforced by `test/test_documentation.py`), including:
  - `docs/benchmarks/2026-09-01-tpch-sf1-dual-mode-native-support.json` (TPC-H SF1 22/22 dual-mode correctness matrix)
  - `docs/benchmarks/2026-08-31-clickbench-1m-tqex-gpu-support-matrix.json` and `2026-08-31-clickbench-1m-tqex-hybrid-support-matrix.json`
  - `docs/benchmarks/clickbench-1m-native-vs-python.json` (historical development regression evidence against the retired pre-native Python engine)
- **Archived legacy dumps (`docs/benchmarks/archive/`)**: The 72 historical pre-schema JSON dumps lacking `schema_version` are archived under `docs/benchmarks/archive/` for provenance and are excluded from active acceptance contracts.
- **Additional repository benchmark scripts**: `test_workloads/clickbench/benchmark_native_vs_duckdb.py` (interleaved TQEX vs DuckDB CPU gate) and `test_workloads/clickbench/verify_clickbench.py` (standalone DuckDB oracle verifier).
