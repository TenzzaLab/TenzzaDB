# TenzzaDB ClickBench Suite

Drop-in [`ClickHouse/ClickBench`](https://github.com/ClickHouse/ClickBench)-compatible benchmark suite for **TenzzaDB *(formerly TQEX)***, plus the 3-stage tie-aware SQL oracle verifier (`verify_oracle.py`) and the `ClickBench/random/` vs ClickHouse widening harness (`run_random_vs_clickhouse.py`). *(Internal environment variables, directory names, and DuckDB mode flags retain the `tqex` / `TQEX_*` prefix for compatibility.)*

## Design & Protocol Compliance

- **Drop-in `benchmark-common.sh` contract**: Implements `benchmark.sh`, `install`, `create.sql`, `load.sql`, `load`, `start`, `stop`, `check`, `query`, `data-size`, `server.py`, `queries.sql`, and `template.json`.
- **Zero tuning (`"tuned": "no"`)**: `server.py` uses Python stdlib `http.server.ThreadingHTTPServer` with zero third-party web frameworks and sets **zero** custom `TQEX_*` capacity tuning environment variables. DuckDB memory limit defaults automatically to ~75% of host physical RAM (integer `GB`, minimum `6GB`) with a local spill directory.
- **`BENCH_DURABLE=no` lifecycle & Pre-Warmed Staging Pool**:
  - `./start` and `./check` (`GET /health`) succeed immediately **before** `hits.db` or `hits.parquet` exists, matching `benchmark-common.sh`.
  - `./load` is idempotent and row-count-agnostic: on the first call (when `hits.db` does not exist), it ingests `hits.parquet` into `hits.db` via `create.sql` + `load.sql` (explicitly casting `EventTime`, `ClientEventTime`, and `LocalEventTime` to `BIGINT` before multiplying by `1000` to avoid INT32 overflow), restarts the server, and invokes `POST /load`. On subsequent per-query restarts (when `hits.db` already exists), `./load` skips rebuilding `hits.db` and only initializes the fresh server session via `POST /load` — which loads `tqex_planner.duckdb_extension` and pre-warms the `4 × 32 MiB` `PinnedRingPool` and `GpuScratchArena` outside timed query runs (`r[0]`).
- **Compressed GPU Execution (`P0 + P1 + P2`), Arbitrary SQL & Concurrent Workers (`ClickBench/random/`)**:
  - `POST /query` executes any arbitrary SQL sent on stdin with zero query-ID lookup and zero query-result caching, times full execution **including fetching and serializing all returned rows** (untruncated TSV on stdout, `%.6f` seconds on stderr), and uses a thread-safe reusable DuckDB cursor pool so `RANDOM_PARALLEL_QUERIES=4` concurrent `./query` workers execute safely in parallel over the single-instance `FastGpuColumnStoreAPI()` and `PinnedRingPool`.
  - Defaults to `mode="auto"`, `device="cuda:0"` (falling back cleanly to `cpu` when no CUDA GPU is available), `read_only=True`. Read-only checkpointed tables automatically activate `< 1 ms` `RowGroupPruner`, predicate-first late materialization, `GpuSparseRgCache`, `COL_FIXED_COMP`, and `COL_VARCHAR_NATIVE_COMP` on whole-query `PhysicalTqexExecution`, while complex arbitrary SQL shapes (e.g. CTEs, window functions, `UNION ALL`, `INTERSECT`, joins, `HAVING`) automatically offload eligible `>= 100K`-row read-only leaf aggregations and single-key `COUNT(*)` Top-N onto the shared `COL_FIXED_COMP` store via childless `LogicalTqexSubtree` / `PhysicalTqexSubtree` (`subtree_grouped_fixed_multi_agg`, fail-safe CPU fallback), with remaining operators running cleanly on DuckDB 1.3.0.
  - Set `TQEX_CLICKBENCH_REQUIRE_NATIVE=1` to fail closed on any fallback, or `TQEX_CLICKBENCH_TRACE_STATUS=1` to include `tqex_hook_status()` and `runtime_mode` (`FAST_ONLY` / `LIBTORCH`) diagnostics in `/query` JSON responses (recorded outside query timing). Inside interactive SQL/Python sessions, query `SELECT * FROM tqex_storage_stats()` to inspect `rg_pruned`, `rg_loaded`, `col_layout`, `compressed_segs_loaded`, `rg_scan_fallback_count`, `eviction_count`, and `resident_bytes` without resetting `tqex_hook_status()`.

## External User Ad-Hoc CLI Boundary & Cold-Run `drop_caches` Methodology

- **External User Ad-Hoc CLI Boundary**: Any read-only checkpointed `.duckdb` database created from Parquet, CSV, or SQL automatically gets P0+P1+P2 cold+hot compressed GPU acceleration through `.venv/bin/tenzza sql --read-only` (or `tqex sql --read-only`). Direct `read_parquet(...)` queries (direct GPU Parquet/Vortex decoding is on the [P3 Roadmap](../../docs/roadmap.md)) and writable/uncheckpointed `.duckdb` tables fail closed cleanly to standard execution with zero errors and zero stale cache.
- **Honest `drop_caches` Cold-Run Reporting (`WSL2` vs `Native Linux`)**:
  - **WSL2 / unprivileged containers (`drop_caches=false`)**: `/proc/sys/vm/drop_caches` is not writable, so cold timings (`r[0]`) measure fresh process startup + cold GPU VRAM upload/execution with warm OS page cache.
  - **Native privileged Linux (`drop_caches=true`)**: `/proc/sys/vm/drop_caches` is flushed before `r[0]`, measuring full NVMe-to-host-to-VRAM cold-start latency.
  - All committed ClickBench artifacts record `drop_caches` status explicitly so cold-run comparisons stay transparent and reproducible.

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `BENCH_TQEX_HOST` | `127.0.0.1` | Server bind / client target host |
| `BENCH_TQEX_PORT` | `8000` | Server bind / client target port |
| `BENCH_TQEX_DB` | `hits.db` | Path to DuckDB database file |
| `BENCH_TQEX_PARQUET` | `hits.parquet` | Source Parquet file for initial `./load` |
| `BENCH_TQEX_DEVICE` | auto (`cuda:0` or `cpu`) | Execution device override |
| `BENCH_TQEX_MODE` | `auto` | TenzzaDB execution mode (`auto`, `tqex-gpu`, `tqex-hybrid`, `duckdb`) |
| `BENCH_TQEX_PIDFILE` | `server.pid` | PID file managed by `./start` and `./stop` |
| `BENCH_TQEX_LOGFILE` | `server.log` | Server log path |
| `TQEX_PYTHON` | `.venv/bin/python` or `python3` | Python interpreter used by `./start` and `./load` |
| `TQEX_CLICKBENCH_REQUIRE_NATIVE` | `0` | Set `1` to disallow DuckDB fallback |
| `TQEX_CLICKBENCH_TRACE_STATUS` | `0` | Set `1` to attach hook telemetry to `/query` JSON |

## Running Drop-In ClickBench

Inside a `ClickHouse/ClickBench` checkout (after copying `benchmarks/clickbench/` to `ClickBench/tqex/`):

```bash
cd tqex
./benchmark.sh
```

Or run the lifecycle directly against a local `hits.parquet` or prebuilt `hits.db`:

```bash
cd benchmarks/clickbench
BENCH_TQEX_DB=/path/to/hits.db ./start
./check
BENCH_TQEX_DB=/path/to/hits.db ./load
printf 'SELECT COUNT(*) FROM hits;\n' | ./query
./data-size
./stop
```

## Tie-Aware SQL Oracle & 43Q JSON Validator

`verify_oracle.py` provides a reusable 3-stage tie-aware SQL oracle (`compare_query_results`) and a ClickBench 43Q schema validator:

```bash
python3 benchmarks/clickbench/verify_oracle.py \
  --validate-43q benchmarks/clickbench/results/<YYYYMMDD>/local-rtx4090-24gb.json \
  --template benchmarks/clickbench/template.json \
  --clickbench-base /path/to/ClickBench
```

## `ClickBench/random/` vs ClickHouse Widening Harness

`run_random_vs_clickhouse.py` implements the exact upstream `ClickBench/random/lib/{metrics,production,validate,driver}.py` scoring and widening rules (`CONSTANT_TIME_ADD = 0.01`, `FAILURE_PENALTY = 5`, `MAX_WIDENING = 2.0`, `CHALLENGER_MAX_WIDENING = 10.0`):

```bash
# Early 5-query widening probe
python3 benchmarks/clickbench/run_random_vs_clickhouse.py \
  --group-json /path/to/ClickBench/random/results/20261112/2ce46201-be57-4fc3-9daf-684c4c53b85d.json \
  --tqex-db /path/to/hits.db \
  --clickhouse-bin /path/to/clickhouse \
  --clickhouse-data /path/to/clickhouse_data \
  --standard-tqex-json benchmarks/clickbench/results/<YYYYMMDD>/local-rtx4090-24gb.json \
  --probe-queries 5 \
  --output /tmp/probe-random-vs-clickhouse.json

# Full 30-query x 3-repeat (parallel=4) head-to-head run (+ optional --clickhouse-threads 8 diagnostic)
python3 benchmarks/clickbench/run_random_vs_clickhouse.py \
  --group-json /path/to/ClickBench/random/results/20261112/2ce46201-be57-4fc3-9daf-684c4c53b85d.json \
  --tqex-db /path/to/hits.db \
  --clickhouse-bin /path/to/clickhouse \
  --clickhouse-data /path/to/clickhouse_data \
  --standard-tqex-json benchmarks/clickbench/results/<YYYYMMDD>/local-rtx4090-24gb.json \
  --clickhouse-threads 8 \
  --output benchmarks/clickbench/results/<YYYYMMDD>/random-vs-clickhouse-local-rtx4090.json

# Validate a committed report (checks schema + recomputes all metrics and verdicts)
python3 benchmarks/clickbench/run_random_vs_clickhouse.py \
  --validate-report benchmarks/clickbench/results/<YYYYMMDD>/random-vs-clickhouse-local-rtx4090.json
```

## Measured Results

All committed official-protocol artifacts under `results/20261206/` were executed with default `mode="auto"`, zero custom `TQEX_*` tuning environment variables (`"tuned": "no"`), and full HTTP/TSV row serialization *(post-P0+P1+P2 multi-GPU RTX 4090 / H20 / MI300X / Colab A100 Cold+Hot results will be added right after final acceptance runs)*:

### 1. ClickBench 100M Official Protocol (43 / 43 Queries, 99,997,497 Rows)

- **Local NVIDIA RTX 4090 24 GB (pre-P0/P1/P2 baseline)** ([`results/20261206/local-rtx4090-24gb.json`](results/20261206/local-rtx4090-24gb.json), validated via `verify_oracle.py --validate-43q` / upstream `ClickBench/validate-results.py`):
  - **Hot Total**: **`0.251 s`** (`4.88 ms` shifted geomean), **Cold Total**: **`97.88 s`** (`drop_caches=false` on unprivileged WSL2), **43/43 DuckDB Oracle PASS**, **43/43 `FAST_ONLY`** (zero LibTorch), `0` cache hits, `0` fallbacks, `0` DuckDB physical children, `data_size = 24.64 GB` (`24,635,256,832` bytes).
  - **Same-machine `ClickHouse 26.12.1.1868`** (recorded in `results/20261206/random-vs-clickhouse-local-rtx4090.json`): **`7.055 s`** (`50.15 ms` geomean, default 32 cores -> **TenzzaDB `28.1x` faster hot total**) / **`8.798 s`** (`61.47 ms` geomean, diagnostic `max_threads=8` -> **TenzzaDB `35.0x` faster hot total**).
  - **Upstream ClickBench references**: ClickBench #1 (`intent-gizmosql`, `0.519 s` -> **2.07x faster**), SiriusDB GH200 (`1.075 s` / `1.453 s` -> **4.28x–5.79x faster**), SiriusDB H100 (`1.499 s` -> **5.97x faster**).
- **Colab NVIDIA A100-SXM4-80GB**:
  - Verified 43/43 live-oracle baseline on official `hits.parquet` ([SOTA report](../../docs/benchmarks/2026-12-06-clickbench-100m-gpu-sota-hot-run.md) / [JSON](../../docs/benchmarks/2026-12-06-clickbench-100m-gpu-sota-hot-run.json)): **`0.308 s`** hot / **`5.56 ms`** shifted geomean, 43/43 Oracle PASS, 43/43 `FAST_ONLY`.
  - Post-refactor auto-SM-8.0 build run via `benchmarks/clickbench/`: **`0.3298 s`** (`0.330 s`) hot / **`6.02 ms`** shifted geomean, 43/43 `FAST_ONLY`, `load_time = 164.99 s`, `data_size = 26.89 GB`, `drop_caches=false` (read-only in Colab container).

### 2. Upstream `ClickBench/random/` (`20261112`, 100M Rows) Head-to-Head vs ClickHouse

- **Validated report**: [`results/20261206/random-vs-clickhouse-local-rtx4090.json`](results/20261206/random-vs-clickhouse-local-rtx4090.json) (`run_random_vs_clickhouse.py --validate-report` exit `0`), 30 unseen LLM SQL queries × 3 repeats × 4 concurrent workers = 90 executions:
  - **TenzzaDB (RTX 4090 + 8-thread DuckDB fallback + `LogicalTqexSubtree`)**: **`36.474 s`** wall time, **`90/90 ok`** (`0` wrong, `0` error, `0` timeout, `0` restarts, `0` crashes), **`22/30`** random queries accelerated on GPU via `subtree_grouped_fixed_multi_agg` (`FAST_ONLY`, `0` fallbacks).
  - **ClickHouse `26.12.1.1868` (default 32 logical cores)**: **`52.268 s`** wall time, `90/90 ok` -> TenzzaDB **`1.43x` faster wall time**, **`standard_gap = 0.2474`**, **`random_gap = 0.5634`** (**`1.77x` faster shifted geomean**, winning **22/30 queries**, up to **17.2x** on `q015` and **15.5x** on `q022`), **`widening = 2.28x`** (**Challenger PASS `<= 10.0x`**, down from `4.78x` before GPU subtree pushdown; Production gate `<= 2.0x` remains open).
  - **ClickHouse `26.12.1.1868` (diagnostic `max_threads=8`)**: **`49.377 s`** wall time, `90/90 ok` -> TenzzaDB **`1.35x` faster wall time**, **`standard_gap = 0.2082`**, **`random_gap = 0.7305`** (**`1.37x` faster shifted geomean**), **`widening = 3.51x`** (**Challenger PASS `<= 10.0x`**, down from `7.19x` before GPU subtree pushdown).
