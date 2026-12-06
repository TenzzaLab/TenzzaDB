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

## 2. Measured ClickBench 100M & `ClickBench/random/` Results

### 2.1 ClickBench 100M Official Protocol (43 / 43 Queries, 99,997,497 Rows)

Driven via the real [`benchmarks/clickbench/`](../benchmarks/clickbench/README.md) HTTP/TSV lifecycle (`start` / `check` / `load` / `query` / `stop`, per-query server restart, 3 tries/query, `Hot = min(try2, try3)`), default `mode="auto"`, and zero custom `TQEX_*` tuning environment variables (`"tuned": "no"`):

| System / Hardware | Total Hot (s) | Shifted Geomean (ms) | Cold Total (s) | Oracle & Execution Integrity |
|---|---:|---:|---:|---|
| **TenzzaDB `auto` (Local RTX 4090 24 GB, post-refactor official protocol)** | **0.251 s** | **4.88 ms** | 97.88 s | **43/43 Oracle PASS**, 43/43 `FAST_ONLY`, 0 cache hits, 0 fallbacks, 0 children, `data_size = 24.64 GB` ([JSON](../benchmarks/clickbench/results/20261206/local-rtx4090-24gb.json), validated by upstream `ClickBench/validate-results.py`) |
| **TenzzaDB `tqex-gpu` (Colab A100-SXM4-80GB, verified 43/43 baseline)** | **0.308 s** | **5.56 ms** | 122.82 s | **43/43 live Oracle PASS**, 43/43 `FAST_ONLY`, 0 fallbacks ([SOTA report](benchmarks/2026-12-06-clickbench-100m-gpu-sota-hot-run.md) / [JSON](benchmarks/2026-12-06-clickbench-100m-gpu-sota-hot-run.json)) |
| **TenzzaDB `auto` (Colab A100-SXM4-80GB, post-refactor auto-SM-8.0 build)** | **0.330 s** | **6.02 ms** | — | 43/43 `FAST_ONLY`, `load_time = 164.99 s`, `data_size = 26.89 GB` *(see Colab note below)* |
| **ClickHouse `26.12.1.1868` (Same machine, default 32 logical cores)** | 7.055 s | 50.15 ms | 9.32 s | Same-machine 43Q comparison in [random-vs-clickhouse JSON](../benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json) (**TenzzaDB 28.1x faster hot total**, `standard_gap = 0.2474`) |
| **ClickHouse `26.12.1.1868` (Same machine, diagnostic `max_threads=8`)** | 8.798 s | 61.47 ms | 9.33 s | Thread-matched 43Q diagnostic (**TenzzaDB 35.0x faster hot total**, `standard_gap = 0.2082`) |
| ClickBench Overall #1 (`intent-gizmosql`, 192-vCPU `c8g.metal-48xl`) | 0.519 s | 8.55 ms | — | Upstream leaderboard ref (`2026-10-12`; **TenzzaDB RTX 4090 2.07x faster**) |
| SiriusDB (`lambda-GH200`, NVIDIA GH200) | 1.075 s / 1.453 s | 14.21 ms / 18.03 ms | — | Upstream leaderboard refs (`2026-03-06` / `2026-03-09`; **TenzzaDB RTX 4090 4.28x–5.79x faster**) |
| SiriusDB (`p5.4xlarge`, NVIDIA H100) | 1.499 s | 18.78 ms | — | Upstream leaderboard ref (`2026-03-09`; **TenzzaDB RTX 4090 5.97x faster**) |

**Honest environment & archival notes**:
- **Local WSL2 `drop_caches`**: `drop_caches` is unavailable (`writable=false`) on unprivileged WSL2, so cold timings (`97.88 s`) reflect OS pagecache state; hot timings (`0.251 s`) reflect warm GPU-resident execution after per-query server restarts (each restarted server cold-uploads needed columns on try 1 and executes warm from VRAM on tries 2–3).
- **Baseline vs post-refactor protocol**: The pre-refactor direct-driver SOTA baseline ([2026-12-06-clickbench-100m-gpu-sota-hot-run.md](benchmarks/2026-12-06-clickbench-100m-gpu-sota-hot-run.md)) measured `0.225 s` (`4.27 ms` geomean) on RTX 4090 restart and `0.258 s` (`4.97 ms`) persistent; the post-refactor `0.251 s` (`4.88 ms`) run includes full HTTP/TSV server serialization overhead under default `mode="auto"` with zero tuning env vars.
- **Colab A100-80GB**: Both the verified 43/43 live-oracle baseline (`0.308 s` / `5.56 ms`) and the post-refactor auto-SM-8.0 `benchmarks/clickbench/` run (`0.3298 s` / `6.02 ms`, `load_time = 164.99 s`, `data_size = 26.89 GB`, `drop_caches` read-only in the Colab container) ran 43/43 `FAST_ONLY`; full 43/43 live-oracle JSON archival under `benchmarks/clickbench/results/` is pending Colab A100 capacity recovery after HTTP 503.

### 2.2 Upstream `ClickBench/random/` (`20261112`, 100M Rows) Head-to-Head vs ClickHouse

Validated artifact: [`benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json`](../benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json) (`run_random_vs_clickhouse.py --validate-report` exit `0`). Group `2ce46201-be57-4fc3-9daf-684c4c53b85d` (`2026-11-12`): **30 unseen LLM-generated SQL queries × 3 repeats × 4 concurrent workers = 90 executions** over 99,997,497 rows on the same machine:

| Engine / Configuration | Wall Time (s) | Executions | `standard_gap` | `random_gap` | Widening (`random / std`) | Verdict |
|---|---:|---|---:|---:|---:|---|
| **TenzzaDB (`mode="auto"`, RTX 4090 + 8-thread DuckDB + `LogicalTqexSubtree`)** | **36.474 s** | **90/90 ok** (0 err/timeout/restart/crash) | — | — | — | **22/30 queries GPU-accelerated** via `subtree_grouped_fixed_multi_agg` (`FAST_ONLY`, 0 fallbacks) |
| **vs ClickHouse `26.12.1.1868` (default 32 logical cores)** | 52.268 s | 90/90 ok | **0.2474** | **0.5634** (**1.77x faster** geomean) | **2.28x** *(down from 4.78x pre-subtree)* | **Challenger PASS (`<= 10.0x`)**; **TenzzaDB 1.43x faster wall time**, wins **22/30 queries** (up to **17.2x** on `q015`, **15.5x** on `q022`) |
| **vs ClickHouse `26.12.1.1868` (diagnostic `max_threads=8`)** | 49.377 s | 90/90 ok | **0.2082** | **0.7305** (**1.37x faster** geomean) | **3.51x** *(down from 7.19x pre-subtree)* | **Challenger PASS (`<= 10.0x`)**; **TenzzaDB 1.35x faster wall time** |

> **Honest Production Gate status**: Upstream `ClickBench/random/` defines **Challenger PASS** at `widening <= 10.0x` (passed with `2.28x` vs 32-core ClickHouse and `3.51x` vs 8-thread ClickHouse) and **Production PASS** at `widening <= 2.0x` (`production_passes = false` at `2.28x`). Extending GPU execution to non-leaf windows/strings/joins to cross `<= 2.0x` is tracked in the [Roadmap](roadmap.md).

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

- **Official ClickBench & `ClickBench/random/` validated artifacts (`benchmarks/clickbench/results/20261206/`)**:
  - [local-rtx4090-24gb.json](../benchmarks/clickbench/results/20261206/local-rtx4090-24gb.json) (43Q official-protocol RTX 4090 100M run, validated by `ClickBench/validate-results.py`)
  - [random-vs-clickhouse-local-rtx4090.json](../benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json) (head-to-head `ClickBench/random/` `20261112` vs `ClickHouse 26.12.1.1868`, validated by `run_random_vs_clickhouse.py --validate-report`)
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
