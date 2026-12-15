# Benchmarks & Multi-Workload Verification

**TenzzaDB *(formerly TQEX)*** validates correctness and performance across **four complementary workloads** — not a single benchmark — with DuckDB 1.3.0 serving as an independent SQL oracle and every DuckDB connection observing the repository's 8-core CPU cap (`cpu_threads <= 8`, enforced by `test/test_cpu_thread_contract.py`).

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

Verifies the real external user workflow end-to-end: writing a fresh arbitrary `events.parquet` file, loading it into DuckDB, running `tqex sql --mode tqex-gpu --device cuda:0 --read-only --require-native --show-status`, and checking exact DuckDB parity, `kernel_tier == "fused"`, `operator_family` (including `subtree_grouped_fixed_multi_agg` GPU subtree pushdown under `--mode auto` on 200K-row CTE/Window/`UNION ALL`/`INTERSECT`/`JOIN` plans), zero self-wipe, zero prepared-statement leaks, and all 4 CLI failure/recovery states:

```bash
TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:0 .venv/bin/python -m pytest -q test/test_sql_cli.py
```

### 1.3 TPC-H SF1 (22 / 22 Queries, `test_workloads/tpch/`)

TenzzaDB executes all 22 canonical TPC-H queries through AST-driven join-aggregate lowerers and composable multi-hash `STAGE_GRAPH` pipelines (zero table/column/literal hardcoding):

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

Verified SF1 dual-mode correctness matrix ([2026-09-01-tpch-sf1-dual-mode-native-support.json](benchmarks/2026-09-01-tpch-sf1-dual-mode-native-support.json)) and Run 2 (`2026-12-06`) GPU `--require-native` re-verification: **22/22 PASS** in both `tqex-gpu` and `tqex-hybrid`, 0 oracle mismatches, 0 fallbacks, 0 DuckDB physical children. Bounded SF0.01 native CPU verification also runs continuously in CI.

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

## 2. Measured ClickBench 100M & `ClickBench/random/` Results (`2026-12-06` – `2026-12-15`)

### 2.1 ClickBench 100M Official Protocol (43 / 43 Queries, 99,997,497 Rows)

Driven via the real [`benchmarks/clickbench/`](../benchmarks/clickbench/README.md) HTTP/TSV lifecycle (`start` / `check` / `load` / `query` / `stop`, official per-query server restart, 3 tries/query, `Hot = min(try2, try3)`), default `mode="auto"`, and **zero** custom `TQEX_*` tuning environment variables (`"tuned": "no"`):

| System / Hardware & OS Page Cache Mode | Cold Total (s) | Cold Shifted Geomean (ms) | Hot Total (s) | Hot Shifted Geomean (ms) | Oracle & Execution Integrity |
|---|---:|---:|---:|---:|---|
| **TenzzaDB `auto` — Cloud AMD Instinct MI325X 256 GB HBM3E (`gfx942`, ROCm 10.0, `2026-12-14`, Genuine Cold Disk / `drop_caches=true` before EVERY query)** | **10.4734 s** *(11.9354 s incl. 43× startup)* | **132.35 ms** *(192.53 ms incl. startup)* | **0.1960 s** | **4.36 ms** | Official DigitalOcean `gpu-mi325x1-256gb-nyc2` (20 vCPU AMD EPYC 9575F, 157 GiB RAM, 5 TB DOSCRATCH NVMe): full `lib/benchmark-common.sh` run with `BENCH_DURABLE=yes`, column-indexed lazy `.tzdb` v2 footer (`22.8 KB` base footer + per-column lazy LZ4 loads), cost-based compressed-domain parallel CPU execution with shared `TzdbCpuPool` and cold-vs-warm resource-aware routing (zero GPU library load on small/ZoneMap-pruned queries), deferred HIP module loading + compressed `--offload-compress` fatbin (`libtqex_rocm_fast.so` `14 MB`) + bounded streaming prefix overlap with zero background warmup threads, and default `.tzdb` v2 columnar compression (**`load_time = 13.992 s`** incl. `sync` — `-42.4%` vs Wave 1 `24.283 s`, **`data_size = 7.84 GB`** / `7,835,560,208 B` — `-57.1%` vs Wave 1 `18.24 GB`, standard ZoneMaps only with `emit_agg_stats=false` by default — zero pre-aggregated block sums or per-value counts — general-purpose FOR/BitPack/GCD-scaled/cross-column ref-delta/Dict/sorted-raw-dict+adaptive Zstd-L3 + ASCII/UTF-8 substream length reads + double-buffered pinned-ring H2D+GPU decode streaming + general algebraic CSE), **`startup_time = 0.034 s`** (median of 3 cold tries — **14.0× faster** than eager-warmup `0.476 s` via zero-SQL direct startup & lazy worker pool, cutting end-to-end effective cold `43Q + 43×startup` by `-55.2%` from `26.63 s -> 11.94 s`), **`concurrent_qps = 452.762`** (10 connections × 600 s, `0.000` error ratio — **3.90×** faster than `intent-gizmosql 116.193 QPS`, **5.35×** faster than #2 untuned `Umbra 84.650 QPS`, and **9.10×** faster than 192-vCPU ClickHouse `49.732 QPS`), genuine `43/43` `/proc/sys/vm/drop_caches=3`, **43/43 double-pass live DuckDB 1.3.0 3-stage Oracle PASS (`86/86` checks)**, **0 fallbacks**, **zero-LibTorch `libtqex_rocm_fast.so`** ([JSON](../benchmarks/clickbench/results/20261214/digitalocean-mi325x-256gb.json), validated via upstream `ClickBench/validate-results.py`). Ranks **#1 Combined (`1.265×` All-Categories untuned vs #2 `elosdb 2.177×`, `1.180×` Default view vs #2 `ClickHouse Cloud 3.196×`, `1.272×` All incl. tuned)**, **#1 Hot (`1.064×` Default / `1.113×` All, `2.65×` faster than `intent-gizmosql`, `2.98×` faster than `elosdb`, `5.48×` faster than `Sirius` GH200, `7.65×` faster than `Sirius` H100)**, **#2 Cold (`1.551×` Default / `1.707×` All, #1 among all `startup_time`-measured systems)**, **#1 Default Data Size (`1.000×`)**, and **#1 Concurrent QPS** in a single untuned run (`"tuned": "no"`). |
| **TenzzaDB `auto` — Cloud NVIDIA H100 SXM5 80 GB HBM3 (`sm_90`, CUDA 13.0, `2026-12-15`, Genuine Cold Disk / `drop_caches=true` before EVERY query)** | **20.3916 s** *(24.8636 s incl. 43× startup)* | **265.37 ms** *(436.45 ms incl. startup)* | **0.2908 s** | **6.38 ms** | Official DigitalOcean `gpu-h100x1-80gb-nyc2` (20 vCPU Intel Xeon Platinum 8468, 235 GiB RAM, 5 TB DOSCRATCH NVMe, CUDA 13.0 / driver 620.70.10): full `lib/benchmark-common.sh` run with `BENCH_DURABLE=yes`, default `.tzdb` v2 column-indexed lazy footer & standard ZoneMaps only (`emit_agg_stats=false`), **`load_time = 19.306 s`** (3.96× faster than `76.40 s`), **`data_size = 7.84 GB`** / `7,839,664,400 B` (`-67.0%` vs `23.77 GB`), **`startup_time = 0.104 s`**, **`concurrent_qps = 323.280`** (10 connections × 600 s, `0.000` error ratio — **6.50×** faster than 192-vCPU ClickHouse `49.732 QPS` and **3.82×** faster than `Umbra 84.650 QPS`), genuine `43/43` `/proc/sys/vm/drop_caches=3`, **43/43 double-pass live DuckDB 1.3.0 3-stage Oracle PASS (`86/86` checks)**, **0 fallbacks**, **zero-LibTorch `libtqex_rocm_fast.so`** ([JSON](../benchmarks/clickbench/results/20261215/digitalocean-h100-80gb.json), validated via upstream `ClickBench/validate-results.py`). Ranks **#2 Combined (`1.551×` Default / `1.662×` All untuned)**, **#2 Hot (`1.221×` Default / `1.277×` All; 1.78× faster than `intent-gizmosql`, 2.01× faster than `elosdb`, 3.70× faster than `Sirius` GH200, 5.15× faster than `Sirius` H100 `1.499 s`)**, **#3 Default Cold (`3.419×`)**, and **#2 Concurrent QPS** — behind only TenzzaDB on MI325X (`"tuned": "no"`). |
| **TenzzaDB `auto` — Local NVIDIA RTX 4090 24 GB (`sm_89`, CUDA 13.1, `2026-12-06`, Warm OS Page Cache / `drop_caches=false`)** | **8.1018 s** *(12.08× vs Run 1)* | **125.88 ms** | **0.1966 s** | **4.24 ms** | **43/43 live DuckDB 1.3.0 CPU Oracle PASS**, **43/43 `FAST_ONLY`**, 0 fallbacks / 0 children / 0 cache / 0 seg fallbacks, `data_size = 24.64 GB` ([JSON](../benchmarks/clickbench/results/20261206/local-rtx4090-24gb.json), validated via upstream `ClickBench/validate-results.py`). Beats same-machine 32-core ClickHouse even on Cold Total (`9.073 s` / Run 1 `9.323 s`) and exceeds the `<= 9.00 s` target. |
| **TenzzaDB `auto` — Local NVIDIA RTX 4090 24 GB (Persistent 43Q mode, `2026-12-06`, Warm OS Page Cache / `drop_caches=false`)** | **2.3225 s** | — | **0.2499 s** | **4.96 ms** | Single persistent server across all 43 queries on 24 GB VRAM; peak VRAM **`17.2 GB`**, **14** clean LRU evictions, **0 OOM**, `FAST_ONLY`, 0 fallbacks. |
| **TenzzaDB `auto` — Cloud AMD Instinct MI300X 192 GB HBM3 (`gfx942`, ROCm 7.2.4, `2026-12-06`, Warm OS Page Cache / `drop_caches=false`)** | **6.058 s** *(18.7× vs pre-comp)* | **117.51 ms** | **0.280 s** | **5.87 ms** | **43/43 live DuckDB 1.3.0 CPU Oracle PASS**, **43/43 `FAST_ONLY`**, 0 fallbacks / 0 children / 0 cache / 0 seg fallbacks (`/root/hits.db`, zero `TQEX_*` tuning). **18.7× faster** cold than pre-compression `112.996 s`; **1.85× faster** hot than ClickBench #1 (`0.519 s`). |
| **TenzzaDB `auto` — Cloud AMD Instinct MI300X 192 GB HBM3 (`gfx942`, ROCm 7.2.4, `2026-12-06`, Genuine Cold Disk / `drop_caches=true` before EVERY query)** | **18.670 s** *(6.1× vs pre-comp)* | **265.21 ms** | **0.283 s** | **5.94 ms** | True NVMe-to-HBM3 cold disk (`sync && echo 3 > /proc/sys/vm/drop_caches` before **every** query); **43/43 live DuckDB 1.3.0 CPU Oracle PASS**, **43/43 `FAST_ONLY`**, 0 fallbacks / 0 children / 0 cache / 0 seg fallbacks. |
| **ClickHouse `26.12.1.1868` (Same machine as RTX 4090, default 32 logical cores, Warm OS Page Cache)** | 9.073 s *(Run 1: 9.323 s)* | 73.20 ms | 6.780 s | 49.14 ms | Same-machine 43Q comparison in [random-vs-clickhouse JSON](../benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json) (**TenzzaDB RTX 4090 is 34.5× faster hot total**, `standard_gap = 0.2408`, and faster on Cold Total `8.1018 s` vs `9.073 s`). |
| **TenzzaDB `tqex-gpu` (Colab A100-SXM4-80GB, pre-P0/P1/P2 verified 43/43 baseline)** | 122.82 s | — | **0.308 s** | **5.56 ms** | Historical pre-compression baseline: **43/43 live Oracle PASS**, 43/43 `FAST_ONLY`, 0 fallbacks ([SOTA report](benchmarks/2026-12-06-clickbench-100m-gpu-sota-hot-run.md) / [JSON](benchmarks/2026-12-06-clickbench-100m-gpu-sota-hot-run.json)); Run 1 post-refactor auto-SM-8.0 `0.330 s` / `6.02 ms` (`43/43 FAST_ONLY`). |
| ClickBench All-Track #1 (`intent-gizmosql`, 192-vCPU `c8g.metal-48xl`) | — | — | 0.519 s | 8.55 ms | Upstream leaderboard ref (`2026-10-12`; **TenzzaDB RTX 4090 2.64× faster**, **MI300X 1.85× faster**) |
| SiriusDB (`lambda-GH200`, NVIDIA GH200) | — | — | 1.076 s / 1.453 s | 14.21 ms / 18.03 ms | Upstream leaderboard refs (`2026-03-06` / `2026-03-09`; **TenzzaDB RTX 4090 5.47×–7.39× faster**, **MI300X 3.84× faster**) |
| SiriusDB (`p5.4xlarge`, NVIDIA H100) | — | — | 1.499 s | 18.78 ms | Upstream leaderboard ref (`2026-03-09`; **TenzzaDB RTX 4090 7.62× faster**) |

**Honest environment, cache-drop & cross-vendor verification notes**:
- **Warm OS Page Cache (`drop_caches=false`) vs Genuine Cold Disk (`drop_caches=true`)**: Unprivileged WSL2 cannot write `/proc/sys/vm/drop_caches` (`drop_caches=false`), so RTX 4090 cold timings (`8.1018 s` per-query restart, `2.3225 s` persistent) measure fresh process startup + cold GPU VRAM load with warm OS page cache (directly comparable to same-machine 32-core ClickHouse `9.073 s` / Run 1 `9.323 s` under identical WSL2 page-cache conditions). On privileged Linux (Cloud AMD Instinct MI300X 192 GB HBM3, `gfx942`, ROCm 7.2.4), we measured **both** warm OS page cache (`6.058 s` Cold / `0.280 s` Hot) **and** genuine cold disk (`sync && echo 3 > /proc/sys/vm/drop_caches` before **every** query: `18.670 s` Cold / `0.283 s` Hot — true NVMe-to-HBM3 cold start, **6.1× faster** than pre-compression `112.996 s`).
- **Run 1 -> Run 2 Cold & Hot Progression**: Enabling P0+P1+P2 compressed GPU execution, `DirectReadOnlyFileView` read-only mmap block reads, and selective row-ID late materialization reduced local RTX 4090 official per-query restart Cold Total from `97.884 s` (Run 1) to **`8.1018 s`** (**12.08× faster**) and Hot Total from `0.251 s` (`4.88 ms`) to **`0.1966 s`** (`4.24 ms`, surpassing even the pre-refactor direct-driver SOTA report's `0.225 s` / `4.27 ms` in [2026-12-06-clickbench-100m-gpu-sota-hot-run.md](benchmarks/2026-12-06-clickbench-100m-gpu-sota-hot-run.md) despite full HTTP/TSV server serialization and zero tuning env vars).
- **AMD ROCm Automated Test Suite (`rocm:0`, MI300X `gfx942`, ROCm 7.2.4)**: **23/23 PASS** (`test_compressed_gpu_execution.py` **8/8**, `test_random_sql_fuzz.py` **5/5**, `test_tcr_fused_ops.py` **10/10**), verifying full CUDA + ROCm parity on the unified `.hip` + AOT TileLang codebase.

### 2.2 Upstream `ClickBench/random/` (`20261112`, 100M Rows) Head-to-Head vs ClickHouse (`2026-12-06`)

Validated artifact: [`benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json`](../benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json) (`run_random_vs_clickhouse.py --validate-report` exit `0`). Group `2ce46201-be57-4fc3-9daf-684c4c53b85d` (`2026-11-12`): **30 unseen LLM-generated SQL queries × 3 repeats × 4 concurrent workers = 90 executions** over 99,997,497 rows on the same machine:

| Engine / Configuration | Wall Time (s) | Executions | `standard_gap` | `random_gap` | Widening (`random / std`) | Verdict |
|---|---:|---|---:|---:|---:|---|
| **TenzzaDB (`mode="auto"`, RTX 4090 + 8-thread DuckDB + `LogicalTqexSubtree`)** | **31.054 s** | **90/90 ok** (0 err/timeout/restart/crash) | — | — | — | Compressed `COL_FIXED_COMP` GPU subtree offload (`subtree_grouped_fixed_multi_agg`, `FAST_ONLY`, 0 fallbacks) |
| **vs ClickHouse `26.12.1.1868` (Same machine, default 32 logical cores)** | 49.379 s | 90/90 ok | **0.2408** | **0.4213** (**2.37× faster** shifted geomean) | **1.75×** *(down from 4.78× pre-subtree and 2.28× in Run 1)* | **Production PASS (`level = "production"`, `production_passes = true`, `<= 2.0×`)**; **TenzzaDB 1.59× faster wall time**, wins **23/30 queries** (up to **20.6×** on `q022`, **18.2×** on `q013`, **16.3×** on `q004`) |

> **Production Gate Achieved (`widening = 1.75× <= 2.0×`)**: Upstream `ClickBench/random/` defines **Challenger PASS** at `widening <= 10.0×` and **Production PASS** at `widening <= 2.0×`. Run 2 passes **both** gates (`standard_gap = 0.2408`, `random_gap = 0.4213`, `widening = 1.75×`, `production_passes = true`, `level = "production"`), beating same-machine 32-core ClickHouse by **2.37×** shifted geomean and **1.59×** wall time across 90 concurrent unseen queries with zero errors, timeouts, restarts, or crashes. Extending GPU lowering to non-leaf windows, string subtrees, and multi-way joins to push widening even closer to `1.0×` is tracked in the [Roadmap](roadmap.md).

---

## 3. Reporting Rules & Measurement Integrity

Every benchmark report in this repository follows strict reproducibility rules:

1. **Hardware, OS, and dataset provenance**: Always record exact GPU model/VRAM, CPU/RAM, driver/CUDA or ROCm version, DuckDB version (`1.3.0`), row count, and whether OS page cache drops (`drop_caches`) were permitted in the test environment.
2. **Execution telemetry & ownership**: Always record `requested_mode`, `selected_engine`, `kernel_tier`, `operator_family`, `support_code`, `native_physical_children`, and `cpu_fallback_executions`. Whole-query native benchmarks (`--require-native` / `tqex-gpu` / ClickBench 43Q) enforce `native_physical_children = 0` and `cpu_fallback_executions = 0`. In `mode="auto"` complex-query workloads (`ClickBench/random/`), report `LogicalTqexSubtree` GPU leaf offload (`subtree_grouped_fixed_multi_agg`) transparently alongside DuckDB fallback execution.
3. **Full result serialization**: Official ClickBench timings measure end-to-end query execution **including fetching and serializing every returned row** (zero output suppression).
4. **Independent oracle**: Correctness verification uses a separate DuckDB connection (`verify_oracle.py`) and never reuses oracle execution as a zero-cost timing sample.
5. **Resource caps**: Local verification and DuckDB comparison runners enforce the 8-core CPU cap (`cpu_threads <= 8`), while `benchmarks/clickbench/server.py` sizes DuckDB `memory_limit` automatically to ~75% of host physical RAM (minimum `6GB`, integer `GB`) with a local spill directory so concurrent `ClickBench/random/` fallback queries never OOM.

---

## 4. Artifact Index & Archive Layout

- **Official ClickBench & `ClickBench/random/` validated artifacts (`benchmarks/clickbench/results/`)**:
  - [20261213/digitalocean-h100-80gb.json](../benchmarks/clickbench/results/20261213/digitalocean-h100-80gb.json) (Official `2026-12-13` DigitalOcean NVIDIA H100 SXM5 80 GB CUDA 13.0 100M `BENCH_DURABLE=yes` run: `76.40 s` Load / `25.7578 s` Cold genuine `43/43 drop_caches=3` / `0.2226 s` Hot / `4.76 ms` shifted geomean, zero LibTorch, validated via `ClickBench/validate-results.py`)
  - [20261214/digitalocean-mi325x-256gb.json](../benchmarks/clickbench/results/20261214/digitalocean-mi325x-256gb.json) (Official `2026-12-14` Wave 4.4.3 DigitalOcean AMD MI325X 256 GB ROCm 10.0 100M full `lib/benchmark-common.sh` `BENCH_DURABLE=yes` run with compressed-domain CPU fast path, bounded streaming GPU init overlap, and default `.tzdb` v2 storage, standard ZoneMaps only / `emit_agg_stats=false` / `tuned=no`: `13.695 s` Load / `7.84 GB` Size / `0.040 s` Startup / `11.9301 s` Cold genuine `43/43 drop_caches=3` (`13.6501 s` incl. `43×` startup, `158.67 ms` shifted GM) / `0.1911 s` Hot / `4.28 ms` Hot GM / `374.737` Concurrent QPS with `0.000` error ratio, Combined `#1` `1.373×`, zero LibTorch, validated via `ClickBench/validate-results.py`)
  - [20261213/digitalocean-mi325x-256gb.json](../benchmarks/clickbench/results/20261213/digitalocean-mi325x-256gb.json) (Wave 1 `2026-12-13` DigitalOcean AMD MI325X 256 GB baseline: `24.283 s` Load / `18.24 GB` Size / `0.301 s` Startup / `10.0040 s` Cold / `0.1622 s` Hot / `362.383` Concurrent QPS)
  - [local-rtx4090-24gb.json](../benchmarks/clickbench/results/20261206/local-rtx4090-24gb.json) (Run 2 `2026-12-06` 43Q official-protocol RTX 4090 100M run: `8.1018 s` Cold / `0.1966 s` Hot, validated via `ClickBench/validate-results.py`)
  - [random-vs-clickhouse-local-rtx4090.json](../benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json) (Run 2 head-to-head `ClickBench/random/` `20261112` vs 32-core `ClickHouse 26.12.1.1868`: `90/90 ok`, `widening = 1.75×`, `level = "production"`, validated via `run_random_vs_clickhouse.py --validate-report`)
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
- **Additional repository benchmark scripts**: `test_workloads/clickbench/benchmark_native_vs_duckdb.py` (interleaved TenzzaDB vs DuckDB CPU gate) and `test_workloads/clickbench/verify_clickbench.py` (standalone DuckDB oracle verifier).
