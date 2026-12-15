# TenzzaDB ClickBench Suite

Drop-in [`ClickHouse/ClickBench`](https://github.com/ClickHouse/ClickBench)-compatible benchmark suite for **TenzzaDB *(formerly TQEX)***, plus the 3-stage tie-aware SQL oracle verifier (`verify_oracle.py`) and the `ClickBench/random/` vs ClickHouse widening harness (`run_random_vs_clickhouse.py`). *(Internal environment variables, directory names, and DuckDB mode flags retain the `tqex` / `TQEX_*` prefix for compatibility.)*

## Design & Protocol Compliance

- **Drop-in `benchmark-common.sh` contract**: Implements `benchmark.sh`, `install`, `create.sql`, `load.sql`, `load`, `start`, `stop`, `check`, `query`, `data-size`, `server.py`, `queries.sql`, and `template.json`.
- **Zero tuning (`"tuned": "no"`) & `template.json` tags**: Both the native C++ HTTP server (`tenzza_http_server`, selected by default when built via `BENCH_TQEX_SERVER=auto`) and the Python fallback (`server.py`, stdlib `http.server.ThreadingHTTPServer` with zero third-party web frameworks) set **zero** custom `TQEX_*` capacity tuning environment variables. DuckDB memory limit defaults automatically to ~75% of host physical RAM (integer `GB`, minimum `6GB`) with a local spill directory. `template.json` uses the durable disk-backed ClickBench tags `["C++", "column-oriented", "DuckDB derivative", "embedded"]` (without `"in-memory"`).
- **`BENCH_DURABLE=yes` lifecycle & Two-State `/health` Readiness Contract**:
  - `benchmark.sh` exports **`BENCH_DURABLE=yes`**, so upstream `benchmark-common.sh` loads `hits.db` once and performs per-query cold restarts (`./stop -> drop_caches -> ./start -> ./check -> ./query × 3`) **without** re-running `./load` between queries.
  - **Two-state `GET /health` contract** (identical in both `tenzza_http_server` and `server.py`):
    - **Pre-load / `:memory:`**: When `BENCH_TQEX_DB` is `:memory:` or does not exist yet on disk (or is a 0-byte file), `GET /health` immediately returns HTTP `200` (`{"status":"ok",...}`), preserving `benchmark-common.sh` `bench_start -> bench_check_loop` before initial `bench_load`.
    - **Existing durable non-empty DB**: When `BENCH_TQEX_DB` exists as a non-empty regular file, `GET /health` eagerly opens the read-only DuckDB catalog, loads `tqex_planner.duckdb_extension`, configures session options, and executes `SELECT 1` with **zero table/column scan** (`tqex_storage_stats()` reports `resident_bytes == 0` and `rg_loaded == 0`) before returning HTTP `200`. If the DB file is corrupt/unopenable or extension loading fails, `GET /health` fails closed with HTTP `503 Service Unavailable` and JSON `{"error":"..."}`.
  - `./check` probes `GET /health` with `curl -sf --max-time 30` (`--max-time 30`) so cold-disk catalog open + extension load + GPU initialization does not prematurely time out during `bench_startup_time` / `bench_check_loop`.
  - `./load` is idempotent and row-count-agnostic: when `hits.db` does not exist yet, it ingests `hits.parquet` atomically (`hits.db.building` -> `hits.db`) via `create.sql` + `load.sql` (explicitly casting `EventTime`, `ClientEventTime`, and `LocalEventTime` to `BIGINT` before multiplying by `1000` to avoid INT32 overflow), restarts the server, waits for `./check`, and calls `POST /load`. If invoked again when `hits.db` already exists, `./load` skips rebuilding `hits.db` and only calls `POST /load`.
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
- **Read-Only Direct Storage Checksum Policy (`DirectReadOnlyFileView`)**:
  - By default (`TQEX_DIRECT_VERIFY_ALL_BLOCKS` unset or `0`), `DirectReadOnlyFileView` verifies the 8-byte DuckDB checksum on the first accessed persistent block (`VerifyFirstBlock`) to confirm file layout while maximizing read-only cold-disk NVMe throughput.
  - Setting `TQEX_DIRECT_VERIFY_ALL_BLOCKS=1` (also `true` / `yes` / `on`, case-insensitive, evaluated dynamically) enables strict lock-free per-block DuckDB checksum verification on **every** accessed persistent block, failing closed to DuckDB's `BufferManager::Pin` (raising DuckDB's authoritative checksum error) on any mismatch.

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `BENCH_TQEX_HOST` | `127.0.0.1` | Server bind / client target host |
| `BENCH_TQEX_PORT` | `8000` | Server bind / client target port |
| `BENCH_TQEX_DB` | `hits.db` | Path to DuckDB database file (paired with companion `hits.tzdb` in default `tenzza` mode) |
| `BENCH_TQEX_STORAGE_MODE` | `tenzza` | Durable storage backend (`tenzza` `.tzdb` v2 columnar file + DuckDB schema shell, `duckdb`, or `parquet`) |
| `BENCH_TQEX_PARQUET` | `hits.parquet` | Source Parquet file for initial `./load` |
| `BENCH_TQEX_DEVICE` | auto (`cuda:0` or `cpu`) | Execution device override |
| `BENCH_TQEX_MODE` | `auto` | TenzzaDB execution mode (`auto`, `tqex-gpu`, `tqex-hybrid`, `duckdb`) |
| `BENCH_TQEX_PIDFILE` | `server.pid` | PID file managed by `./start` and `./stop` |
| `BENCH_TQEX_LOGFILE` | `server.log` | Server log path |
| `TQEX_PYTHON` | `.venv/bin/python` or `python3` | Python interpreter used by `./start` and `./load` |
| `BENCH_TQEX_SERVER` | `auto` | HTTP server backend (`auto` prefers C++ `tenzza_http_server` when built, `cpp`, or `python` `server.py`) |
| `TQEX_CLICKBENCH_REQUIRE_NATIVE` | `0` | Set `1` to disallow DuckDB fallback |
| `TQEX_CLICKBENCH_TRACE_STATUS` | `0` | Set `1` to attach hook telemetry to `/query` JSON |
| `TQEX_DIRECT_VERIFY_ALL_BLOCKS` | `0` | Set `1` (`true`/`yes`/`on`) for strict lock-free per-block DuckDB checksum verification on read-only direct `mmap` reads (default verifies first accessed block via `VerifyFirstBlock`) |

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

## Measured Results (`2026-12-06` – `2026-12-15`)

All official-protocol measurements below were executed with default `mode="auto"`, **zero** custom `TQEX_*` tuning environment variables (`"tuned": "no"`), and full HTTP/TSV row serialization:

### 1. ClickBench 100M Official Protocol (43 / 43 Queries, 99,997,497 Rows)

- **Cloud AMD Instinct MI325X 256 GB HBM3E (`gfx942`, ROCm 10.0, Official `lib/benchmark-common.sh`, `BENCH_DURABLE=yes`, Genuine Cold Disk / `43/43` `drop_caches=3`)** ([`results/20261214/digitalocean-mi325x-256gb.json`](results/20261214/digitalocean-mi325x-256gb.json), validated via `verify_oracle.py --validate-43q` / upstream `ClickBench/validate-results.py`):
  - **Storage & Load**: Default `.tzdb` v2 durable columnar compression with column-indexed lazy footer (`22.8 KB` base footer + per-column lazy LZ4 loads) and standard ZoneMaps only (`emit_agg_stats=false` by default — zero pre-aggregated block sums or per-value counts, `"tuned": "no"`; `7.84 GB` / `7,835,560,208 B`, `-57.1%` vs Wave 1 `18.24 GB`, **#1 Default Data Size**), **`load_time = 13.992 s`** (incl. `sync`, `-42.4%` vs Wave 1 `24.283 s`), **`startup_time = 0.034 s`** (median of 3 cold restarts with `drop_caches=3`, **14.0× faster** than eager-warmup `0.476 s` via zero-SQL direct startup, lazy HTTP worker pool, and deferred HIP module loading with zero background warmup threads).
  - **Cold Total**: **`10.4734 s`** raw (`132.35 ms` shifted geomean — **2.40× faster** shifted geomean than Wave 4.3 `318.14 ms`) / **`11.9354 s`** effective including `43 × startup_time` (`192.53 ms` shifted geomean — **2.23× faster** end-to-end than eager-warmup `26.63 s`, **#2 Cold overall (`1.551×` Default / `1.707×` All), #1 among all `startup_time`-measured systems**).
  - **Hot Total**: **`0.1960 s`** (`4.36 ms` shifted geomean — **2.65× faster** than `intent-gizmosql 0.519 s`, **2.98× faster** than `elosdb 0.584 s`, **5.48× faster** than `Sirius` GH200 `1.075 s`, **7.88× faster** than 192-vCPU ClickHouse `1.545 s`, **15.36× faster** than 192-vCPU DuckDB `3.011 s`).
  - **Concurrent QPS (10 connections × 600 s)**: **`452.762 QPS`** (`0.000` error ratio, `+24.9%` vs Wave 1 `362.383 QPS`, **3.90× faster** than `intent-gizmosql 116.193 QPS`, **5.35× faster** than #2 untuned `Umbra 84.650 QPS`, **9.10× faster** than 192-vCPU ClickHouse `49.732 QPS`), **Combined `#1` (`1.265×` All-Categories untuned vs #2 `elosdb 2.177×`; `1.180×` Default view vs #2 `ClickHouse Cloud 3.196×`)**, **43/43 double-pass live DuckDB 1.3.0 3-stage Oracle PASS (`86/86` checks)**, zero-LibTorch `libtqex_rocm_fast.so`.

- **Cloud NVIDIA H100 80 GB HBM3 (`sm_90`, CUDA 13.0, Official `lib/benchmark-common.sh`, `BENCH_DURABLE=yes`, Genuine Cold Disk / `43/43` `drop_caches=3`)** ([`results/20261215/digitalocean-h100-80gb.json`](results/20261215/digitalocean-h100-80gb.json), validated via `verify_oracle.py --validate-43q` / upstream `ClickBench/validate-results.py`):
  - **Storage & Load**: Default `.tzdb` v2 durable columnar compression with column-indexed lazy footer and standard ZoneMaps only (`emit_agg_stats=false`, `"tuned": "no"`; `7.84 GB` / `7,839,664,400 B`, `-67.0%` vs `23.77 GB`), **`load_time = 19.306 s`** (incl. `sync`, **3.96× faster** than `76.40 s`), **`startup_time = 0.104 s`** (median of 3 cold restarts with `drop_caches=3`).
  - **Cold Total**: **`20.3916 s`** raw (`265.37 ms` shifted geomean) / **`24.8636 s`** effective incl. `43 × startup_time` (`436.45 ms` shifted geomean, **#3 Default Cold `3.419×`**).
  - **Hot Total**: **`0.2908 s`** (`6.38 ms` shifted geomean — **5.15× faster** than `Sirius` H100 `1.499 s`, **3.70× faster** than `Sirius` GH200 `1.075 s`, **2.01× faster** than 192-vCPU `elosdb 0.584 s`, **5.31× faster** than 192-vCPU ClickHouse `1.545 s`).
  - **Concurrent QPS (10 connections × 600 s)**: **`323.280 QPS`** (`0.000` error ratio, **6.50× faster** than 192-vCPU ClickHouse `49.732 QPS` and **3.82× faster** than `Umbra 84.650 QPS`), **Combined `#2`** (`1.551×` Default / `1.662×` All untuned — behind only TenzzaDB MI325X), **43/43 double-pass live DuckDB 1.3.0 3-stage Oracle PASS (`86/86` checks)**, zero-LibTorch `libtqex_rocm_fast.so`.

- **Local NVIDIA RTX 4090 24 GB (`sm_89`, CUDA 13.1, Warm OS Page Cache / `drop_caches=false` on unprivileged WSL2)** ([`results/20261206/local-rtx4090-24gb.json`](results/20261206/local-rtx4090-24gb.json), validated via `verify_oracle.py --validate-43q` / upstream `ClickBench/validate-results.py`):
  - **Cold Total**: **`8.1018 s`** (`125.88 ms` shifted geomean — **12.08× faster** than Run 1 `97.884 s`, beating same-machine 32-core ClickHouse Cold `9.073 s` / Run 1 `9.323 s` and our `<= 9.00 s` target).
  - **Hot Total**: **`0.1966 s`** (`4.24 ms` shifted geomean), **43/43 live DuckDB 1.3.0 CPU Oracle PASS**, **43/43 `FAST_ONLY`** (zero LibTorch), `0` fallbacks / `0` DuckDB physical children / `0` cache hits / `0` segment scan fallbacks, `data_size = 24.64 GB` (`24,635,256,832` bytes).
  - **Persistent-mode 43Q (24 GB VRAM)**: Cold **`2.3225 s`**, Hot **`0.2499 s`** (`4.96 ms` shifted geomean), peak VRAM **`17.2 GB`**, **14** clean LRU evictions, **0 OOM**, `FAST_ONLY`, `0` fallbacks.
  - **Same-machine `ClickHouse 26.12.1.1868` (default 32 cores)** (recorded in `results/20261206/random-vs-clickhouse-local-rtx4090.json`): **`6.780 s`** Hot (`49.14 ms` shifted geomean -> **TenzzaDB `34.5×` faster hot total**) and **`9.073 s`** Cold (Run 1: `9.323 s` Cold / `7.055 s` Hot).
  - **Upstream ClickBench references**: ClickBench All-Track #1 (`intent-gizmosql`, `0.519 s` -> **2.64× faster**), SiriusDB GH200 (`1.076 s` / `1.453 s` -> **5.47×–7.39× faster**), SiriusDB H100 (`1.499 s` -> **7.62× faster**).
- **Cloud AMD Instinct MI300X 192 GB HBM3 (`gfx942`, ROCm 7.2.4, 100M `/root/hits.db`, official per-query restart, zero `TQEX_*` tuning, 43/43 live DuckDB 1.3.0 CPU Oracle PASS, 43/43 `FAST_ONLY`, 0 fallbacks / 0 children / 0 cache / 0 seg fallbacks)**:
  - **Warm OS Page Cache (`drop_caches=false`)**: Cold Total **`6.058 s`** (`117.51 ms` shifted geomean — **18.7× faster** than pre-compression `112.996 s`), Hot Total **`0.280 s`** (`5.87 ms` shifted geomean — **1.85× faster** than ClickBench #1 `0.519 s` and **3.84× faster** than SiriusDB GH200 `1.076 s`).
  - **Genuine Cold Disk (`sync && echo 3 > /proc/sys/vm/drop_caches` before EVERY query, true NVMe-to-HBM3)**: Cold Total **`18.670 s`** (`265.21 ms` shifted geomean — **6.1× faster** than `112.996 s`), Hot Total **`0.283 s`** (`5.94 ms` shifted geomean).
  - **ROCm Automated Test Suite (`rocm:0`)**: **23/23 PASS** (`test_compressed_gpu_execution.py` 8/8, `test_random_sql_fuzz.py` 5/5, `test_tcr_fused_ops.py` 10/10).
- **Colab NVIDIA A100-SXM4-80GB (pre-P0/P1/P2 / Run 1 baseline)**:
  - Verified 43/43 live-oracle baseline on official `hits.parquet` ([SOTA report](../../docs/benchmarks/2026-12-06-clickbench-100m-gpu-sota-hot-run.md) / [JSON](../../docs/benchmarks/2026-12-06-clickbench-100m-gpu-sota-hot-run.json)): **`0.308 s`** hot / **`5.56 ms`** shifted geomean, 43/43 Oracle PASS, 43/43 `FAST_ONLY`.
  - Run 1 post-refactor auto-SM-8.0 build run via `benchmarks/clickbench/`: **`0.3298 s`** (`0.330 s`) hot / **`6.02 ms`** shifted geomean, 43/43 `FAST_ONLY`, `load_time = 164.99 s`, `data_size = 26.89 GB`, `drop_caches=false` (read-only in Colab container).

### 2. Upstream `ClickBench/random/` (`20261112`, 100M Rows) Head-to-Head vs ClickHouse

- **Validated report**: [`results/20261206/random-vs-clickhouse-local-rtx4090.json`](results/20261206/random-vs-clickhouse-local-rtx4090.json) (`run_random_vs_clickhouse.py --validate-report` exit `0`), 30 unseen LLM SQL queries × 3 repeats × 4 concurrent workers = 90 executions:
  - **TenzzaDB (`mode="auto"`, RTX 4090 + 8-thread DuckDB + `LogicalTqexSubtree`)**: **`31.054 s`** wall time, **`90/90 ok`** (`0` wrong, `0` error, `0` timeout, `0` restarts, `0` crashes).
  - **ClickHouse `26.12.1.1868` (same machine, default 32 logical cores)**: **`49.379 s`** wall time, `90/90 ok` -> TenzzaDB **`1.59×` faster wall time**, **`standard_gap = 0.2408`**, **`random_gap = 0.4213`** (**`2.37×` faster shifted geomean** on unseen random queries, winning **23/30 queries**, up to **20.6×** on `q022`, **18.2×** on `q013`, and **16.3×** on `q004`), **`widening = 1.75× <= 2.0×` -> `level = "production"` (`production_passes = true`)** (down from `4.78×` pre-subtree and `2.28×` in Run 1).
