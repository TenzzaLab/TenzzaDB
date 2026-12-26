# Benchmarks & Multi-Workload Verification

**TenzzaDB** validates correctness and performance across a **7-pillar verification platform** (`verification/`) and multiple real analytical workloads — not a single benchmark — with stock DuckDB serving as an independent SQL oracle.

Every number in **Section 2** is empirically measured from committed, reproducible artifacts. Planned **Wave A–B** engineering gates in **Section 3** are marked explicitly as targets and are never presented as measured results until verified in CI/hardware runs.

---

## 1. Four-Tier Verification Pyramid (`Makefile`)

| Tier | Command | Scope & Cadence |
|---|---|---|
| **Tier 1** | `make verify-quick` | Core `tests/` (unit, contract, C ABI, TileLang, CLI, fuzz) + smoke `verification.differential` + `verification.plan_fuzz` + `verification/variants/` (~1–2 min) |
| **Tier 2** | `make verify-full` | 11 extension `ctest` targets + `tests/` + 6-profile `verification.differential` (`uniform,skew,nulls,empty,wide,nonfinite`) + `plan_fuzz` + `subplan_equiv` + `variants/` + `chaos/` + `generalization/` + TPC-H 22Q (~10 min) |
| **Tier 3** | `make verify-nightly` | `verify-full` + SQLGlot AST mutations (`--mutations 32 --guided 8 --cover-strength 3 --budgets 0,256 --reduce 2` with `ddmin` minimization) (~30–45 min) |
| **Tier 4** | `make verify-weekly` | 1M-row multi-thread (`--threads 1,4,8,16`) throughput & physical-profile verification + 100M `verification/perf_gate/` (43Q / 39Q-vs-CH / Random-30Q) (~60 min) |

### Workload Entrypoints

- **Random Schema & SQL Differential Fuzzer**: `.venv/bin/python -m pytest -q tests/test_random_sql_fuzz.py`
- **Ad-Hoc Parquet / DuckDB SQL CLI Journey**: `.venv/bin/python -m pytest -q tests/test_sql_cli.py`
- **TPC-H SF1 (22 / 22 Queries)**:
  ```bash
  .venv/bin/python -m verification.workloads.tpch.prepare_tpch --scale-factor 1 --database /tmp/tpch-sf1.duckdb
  .venv/bin/python -m verification.workloads.tpch.verify_tpch --database /tmp/tpch-sf1.duckdb --mode gpu --device auto --require-native --queries all
  ```
- **Drop-In ClickBench 100M & `ClickBench/random/`**:
  ```bash
  make bench-clickbench                                        # bounded ClickBench suite tests
  make bench-clickbench DB=/path/to/hits.duckdb MODE=gpu       # 43Q oracle verification
  make bench-clickbench CLICKBENCH_SUITE=1                     # upstream ClickHouse/ClickBench runner
  ```
  See [`benchmarks/clickbench/README.md`](../benchmarks/clickbench/README.md) for `verify_oracle.py` and `run_random_vs_clickhouse.py`.

---

## 2. Measured Baseline Results (`2026-12-06` – `2026-12-26`)

### 2.1 ClickBench 100M Official Protocol (43 / 43 Queries, 99,997,497 Rows)

Driven via [`benchmarks/clickbench/`](../benchmarks/clickbench/README.md) HTTP/TSV lifecycle (`start` / `check` / `load` / `query` / `stop`, official per-query server restart, 3 tries/query, `Hot = min(try2, try3)`), default `mode="auto"`, `flags=0x0`, `emit_agg_stats=false`, and **zero** custom tuning env vars (`"tuned": "no"`):

| System / Hardware & OS Page Cache Mode | Cold Total (s) | Cold Shifted GM (ms) | Hot Total (s) | Hot Shifted GM (ms) | Artifact & Verification |
|---|---:|---:|---:|---:|---|
| **TenzzaDB `auto` — AMD Instinct MI325X 256 GB (`gfx942`, ROCm 10.0, Genuine Cold Disk / `43/43 drop_caches=3`)** | **10.4734 s** *(11.9354 s incl. startup)* | **132.35 ms** | **0.1960 s** | **4.36 ms** | `load_time = 13.992 s`, `data_size = 7.84 GB`, `startup_time = 0.034 s`, `452.762 QPS` (10 conn × 600 s, `0.000` err), 43/43 double-pass DuckDB 1.3.0 Oracle PASS ([JSON](../benchmarks/clickbench/results/20261214/digitalocean-mi325x-256gb.json)). |
| **TenzzaDB `auto` — NVIDIA H100 SXM5 80 GB (`sm_90`, CUDA 13.0, Genuine Cold Disk / `43/43 drop_caches=3`)** | **20.3916 s** *(24.8636 s incl. startup)* | **265.37 ms** | **0.2908 s** | **6.38 ms** | `load_time = 19.306 s`, `data_size = 7.84 GB`, `startup_time = 0.104 s`, `323.280 QPS` (10 conn × 600 s, `0.000` err), 43/43 double-pass DuckDB 1.3.0 Oracle PASS ([JSON](../benchmarks/clickbench/results/20261215/digitalocean-h100-80gb.json)). |
| **TenzzaDB `auto` — Local NVIDIA RTX 4090 24 GB (`sm_89`, CUDA 13.1, Warm OS Page Cache / WSL2)** | **8.1018 s** *(persistent: 2.3225 s)* | **125.88 ms** | **0.1966 s** *(persistent: 0.2499 s)* | **4.24 ms** *(persistent: 4.96 ms)* | Persistent peak VRAM `17.2 GB` (`0` OOM), 43/43 DuckDB 1.3.0 Oracle PASS, 0 fallbacks ([JSON](../benchmarks/clickbench/results/20261206/local-rtx4090-24gb.json)). |
| **TenzzaDB `auto` — AMD Instinct MI300X 192 GB (`gfx942`, ROCm 7.2.4, Warm / Genuine Cold Disk)** | **6.058 s** / **18.670 s** | **117.51 / 265.21 ms** | **0.280 s** / **0.283 s** | **5.87 / 5.94 ms** | 43/43 DuckDB 1.3.0 Oracle PASS on both warm OS cache and genuine `drop_caches=3` NVMe-to-HBM3 ([ClickBench README](../benchmarks/clickbench/README.md)). |
| **ClickHouse `26.12.1.1868` (Same machine as RTX 4090, 32 logical cores, Warm OS Page Cache)** | 9.073 s | 73.20 ms | 6.780 s | 49.14 ms | Same-machine reference ([JSON](../benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json)): TenzzaDB RTX 4090 **34.5x faster** hot total (`standard_gap = 0.2408`). |
| Upstream ClickBench References (`intent-gizmosql`, `elosdb`, `Sirius` GH200 / H100) | — | — | 0.519 / 0.584 / 1.075 / 1.499 s | — | Upstream ClickBench leaderboard references. |

### 2.2 Upstream `ClickBench/random/` (`20261112`, 100M Rows) & v2 Push-Based Pipeline Verification

Validated official 4-worker artifact: [`benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json`](../benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json) (30 unseen LLM SQL queries × 3 repeats × 4 concurrent workers = 90 executions):

| Engine | Wall Time (s) | Executions | `standard_gap` | `random_gap` | Widening (`random / std`) | Verdict |
|---|---:|---|---:|---:|---:|---|
| **TenzzaDB (`mode="auto"`, RTX 4090)** | **31.054 s** | **90/90 ok** | — | — | — | 0 errors / timeouts / restarts / crashes |
| **vs ClickHouse `26.12.1.1868` (32 logical cores)** | 49.379 s | 90/90 ok | **0.2408** | **0.4213** (**2.37x faster** GM) | **1.75x <= 2.0x** | **Production PASS (`level = "production"`)**; TenzzaDB **1.59x faster** wall time, wins 23/30 queries |

- **v2 Push-Based Pipeline RTX 4090 100M Verification**: ClickBench 43Q **`250.39 ms`** (`tenzza_server` TSV 5x-min) / **`256.54 ms`** (Python `tenzza.connect()` 5x-min; commit `aa38b26`, with TPC-DS SF10 `99/99` PASS at `2,456.24 ms` 5x-min; and **`257.33 ms`** best-sum / `263.05 ms` median-sum, `0` fallbacks, `0` evictions, `0` host scalar rows at commit `f88fb7d`), Poison-Corpus Differential Fuzzer **`54/54` PASS** on CUDA (`tests/test_poison_corpus_differential_fuzzer.py`, `DS=0` & `DS=1`, `TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR=1`, commit `eb4e125`), **`11/11` `ctest` PASS**, and zero-hack general execution verified under `TENZZA_DISABLE_SPECIALIZATIONS=1`.

### 2.3 Apple Silicon M5 Metal 4 Live Verification (`engine/metal/`)

Measured live on macOS `arm64` Apple Silicon M5 (`libtenzza_engine.dylib`, Unified Memory Architecture, zero-copy `.tzdb` `mmap`, `MTLIOCommandQueue`, GPU codecs, and compressed column residency; repo commit `2d686d6`, compared against 10-thread DuckDB CPU):

| Suite / Verification Gate | Parity & Safety Signal | Verified Result |
|---|---|---|
| **Extension CTest & Pure-C11 ABI** | `0` warnings under `-Werror`, exact **`184`** C ABI exports | **`11 / 11` PASS** |
| **Metal Shader Validation Regressions** | `MTL_SHADER_VALIDATION=1` (`0` shader validation faults) | **`3 / 3` PASS** |
| **ClickBench 43Q @ 10M** | `43/43` DuckDB oracle match (`CB_Q14` `13.56 ms` vs `98.3 ms` prior) | **`4.74x` Total** (`2.05x` Pure GM) |
| **TPC-H SF10 (22 / 22)** | `22/22` DuckDB oracle match (**`Q21` `85.5–101.6 ms`** vs `2,488 ms` prior) | **`2.06x` Total / `2.42x` Pure GM** |
| **ClickBench/random 30Q @ 10M** | `30/30` PASS (`R02` `DS=0` & `DS=1` verified) | **`1.44x` Total / `2.06x` Pure GM** |

- *Note*: Dedicated 100M-scale Apple Silicon M5 ClickBench and remote Parquet Cold-Run JSON artifacts are pending Wave A runs and are not published until verified and committed.

### 2.4 Measured Resource Footprint Baseline (Pre-Wave-A Slimming)

Transparently recording current measured baselines before Wave A slimming (`WA-01..WA-04`) lands:

| Metric | Measured Baseline (`v2` Snapshot) | Source / Context |
|---|---|---|
| **ClickBench 100M Persistent Peak VRAM (RTX 4090 24 GB)** | **`17.2 GB`** (`0` OOM, 43/43 queries) | Local RTX 4090 persistent run ([ClickBench README](../benchmarks/clickbench/README.md)) |
| **ClickBench 100M Compressed Storage Size (`.tzdb` v2)** | **`7.84 GB`** (`7,835,560,208 B` on MI325X) | `flags=0x0`, `emit_agg_stats=false` ([JSON](../benchmarks/clickbench/results/20261214/digitalocean-mi325x-256gb.json)) |
| **ClickBench 100M Cold Startup (Server Process)** | **`0.034 s`** (MI325X) / **`0.104 s`** (H100) | Official `startup_time` ([MI325X JSON](../benchmarks/clickbench/results/20261214/digitalocean-mi325x-256gb.json), [H100 JSON](../benchmarks/clickbench/results/20261215/digitalocean-h100-80gb.json)) |
| **`libtenzza_engine.so` Footprint (Pre-Slimming CUDA 12.0)** | **`170 MB`** (`.nv_fatbin = 154.68 MB` uncompressed, `2,032` dynamic symbols) | Local pre-Wave-A single-arch `sm_89` dev-build measurement snapshot prior to `WA-S2` fatbin compression & `--version-script` *(not a committed `2d686d6` JSON artifact)* |
| **`tenzza.duckdb_extension` Footprint (Dynamic Dev Build)** | **`11 MB`** (`not stripped`, `.text = 7.49 MB`) | Local pre-Wave-A `EXTENSION_STATIC_BUILD=OFF` dev-build measurement snapshot prior to `WA-S2` link-time `-Wl,-s` *(not a committed `2d686d6` JSON artifact)* |

---

## 3. Wave A & Wave B Engineering Targets (Planned — Not Yet Measured)

The table below lists **target release gates** defined in the vNext specification (`WA-01..WA-10`, `WB-01..WB-08`, plus v2 `SC-11` RTX 4090 regression locks). These are **not** measured results until each slice completes and commits verification outputs:

| Dimension | Planned Target / Release Gate | Target Slice |
|---|---|---|
| **Cold `LOAD tenzza;` Latency** | **`< 10 ms`** median (10 cold trials, `0` `dlopen`, `0` GPU threads, `0 B` VRAM) | `WA-S3` (`WA-04`) |
| **Observer-Safe `tenzza_status()`** | **`< 0.05 ms`** pre-`dlopen` OS probe (`LAZY_READY` / `MISSING_ENGINE_LIBRARY` / `NO_GPU_DEVICE`) | `WA-S3` (`WA-05`) |
| **Good GPU Citizen Idle VRAM** | **`0 B`** idle across all 6 non-store pools after `tenzza_reclaim()` or `tenzza_idle_trim_ms` quiescence; `0` sibling OOM at 65%–75% external VRAM occupancy | `WA-S1`, `WA-S7b` (`WA-01`, `WA-02`) |
| **Slimmed `libtenzza_engine.so` (Single-Arch)** | **`<= 65 MB`** hard / **`<= 55 MB`** target (CUDA 12.0 LZ4); **`<= 42 MB`** (CUDA 12.8+ Zstd); exact C ABI exports (`--version-script`) | `WA-S2`, `WA-S7a` (`WA-03`) |
| **Slimmed Extension & Community `.gz` / PyPI Wheel** | Dynamic ext **`<= 9.5 MB`** (`<= 8.0 MB` post-Phase-3); Community static `.gz` **`osx_arm64 <= 18 MB`**, **`linux_amd64 <= 15 MB`**; compact PyPI CUDA wheel **`< 100 MB`** | `WA-S2`, `WA-S7c` (`WA-03`, `WA-09`) |
| **Remote Lakehouse Cold-Run Pruning Efficiency** | Transferred bytes **`<= 1.15x`** compressed surviving columns on `s3://`/`http(s)://`/`hf://`/`DuckLake`; `0` remote Range-GETs on validated warm cache hits | `WA-S4a`, `WA-S4b` (`WA-06`, `WA-07`) |
| **RTX 4090 `SC-11` Non-Regression Perf Lock** | ClickBench 43Q **`<= 266 ms`**, Random 30Q **`<= 1,550 ms`**, TPC-H SF10 **`<= 295 ms`**, median `planning_us < 300 us` | Continuous (`WA-DELIVERY` / `WB-DELIVERY`) |
| **Wave B 29x Agent Loop Targets** | Single-pass `SUMMARIZE` (`1` GPU scan); dict-domain fuzzy **`>= 10x`** vs flat scan; **`< 1 ms`** 0-row skip (`0` FN on 500Q fuzzer); **`0`** L1 JIT recompiles; **`0`** repeated H2D bytes on L3 `TEMP TABLE` relay | `WB-S1..WB-S5` (`WB-01..WB-06`) |

---

## 4. Measurement Integrity Rules

1. **Full Provenance**: Record exact GPU/VRAM, CPU/RAM, CUDA/ROCm/Metal toolchain version, DuckDB version, row count, and `drop_caches` status (`true` on privileged Linux vs `false` on WSL2/unprivileged containers).
2. **Untuned Default Format**: Benchmarks run with `"tuned": "no"`, `.tzdb` `flags=0x0`, `emit_agg_stats=false`, zero query-result caching, and full untruncated TSV row serialization.
3. **Strict Separation of Measured vs. Target**: Never report planned Wave A–D targets or illustrative workflow examples as measured results.
4. **Independent Oracle**: Correctness verification uses a separate stock DuckDB connection (`benchmarks/clickbench/verify_oracle.py`).
5. **Archived Historical Reports**: Official ClickBench JSONs live under `benchmarks/clickbench/results/`, and schema-versioned engineering reports live under `docs/benchmarks/`.
