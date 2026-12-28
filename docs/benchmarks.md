# Benchmarks & Multi-Workload Verification

**TenzzaDB** validates correctness and performance across a **7-pillar verification platform** (`verification/`) and multiple real analytical workloads — not a single benchmark — with DuckDB 1.3.0 serving as an independent SQL oracle.

---

## 1. Four-Tier Verification Pyramid (`Makefile`)

| Tier | Command | Scope & Cadence |
|---|---|---|
| **Tier 1** | `make verify-quick` | Core `tests/` (unit, contract, C ABI, TileLang, CLI, fuzz) + smoke `verification.differential` + `verification.plan_fuzz` + `verification/variants/` (~1–2 min) |
| **Tier 2** | `make verify-full` | 9 extension `ctest` targets + `tests/` + 6-profile `verification.differential` (`uniform,skew,nulls,empty,wide,nonfinite`) + `plan_fuzz` + `subplan_equiv` + `variants/` + `chaos/` + `generalization/` + TPC-H 22Q (~10 min) |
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

## 2. Measured ClickBench 100M & `ClickBench/random/` Results (`2026-12-06` – `2026-12-15`)

### 2.1 ClickBench 100M Official Protocol (43 / 43 Queries, 99,997,497 Rows)

Driven via [`benchmarks/clickbench/`](../benchmarks/clickbench/README.md) HTTP/TSV lifecycle (`start` / `check` / `load` / `query` / `stop`, official per-query server restart, 3 tries/query, `Hot = min(try2, try3)`), default `mode="auto"`, `flags=0x0`, `emit_agg_stats=false`, and **zero** custom tuning env vars (`"tuned": "no"`):

| System / Hardware & OS Page Cache Mode | Cold Total (s) | Cold Shifted GM (ms) | Hot Total (s) | Hot Shifted GM (ms) | Artifact & Verification |
|---|---:|---:|---:|---:|---|
| **TenzzaDB `auto` — AMD Instinct MI325X 256 GB (`gfx942`, ROCm 10.0, Genuine Cold Disk / `43/43 drop_caches=3`)** | **10.4734 s** *(11.9354 s incl. startup)* | **132.35 ms** | **0.1960 s** | **4.36 ms** | `load_time = 13.992 s`, `data_size = 7.84 GB`, `startup_time = 0.034 s`, `452.762 QPS` (10 conn × 600 s, `0.000` err), 43/43 double-pass DuckDB 1.3.0 Oracle PASS ([JSON](../benchmarks/clickbench/results/20261214/digitalocean-mi325x-256gb.json)). |
| **TenzzaDB `auto` — NVIDIA H100 SXM5 80 GB (`sm_90`, CUDA 13.0, Genuine Cold Disk / `43/43 drop_caches=3`)** | **20.3916 s** *(24.8636 s incl. startup)* | **265.37 ms** | **0.2908 s** | **6.38 ms** | `load_time = 19.306 s`, `data_size = 7.84 GB`, `startup_time = 0.104 s`, `323.280 QPS` (10 conn × 600 s, `0.000` err), 43/43 double-pass DuckDB 1.3.0 Oracle PASS ([JSON](../benchmarks/clickbench/results/20261215/digitalocean-h100-80gb.json)). |
| **TenzzaDB `auto` — Local NVIDIA RTX 4090 24 GB (`sm_89`, CUDA 13.1, Warm OS Page Cache / WSL2)** | **8.1018 s** *(persistent: 2.3225 s)* | **125.88 ms** | **0.1966 s** | **4.24 ms** | 43/43 DuckDB 1.3.0 Oracle PASS, 0 fallbacks ([JSON](../benchmarks/clickbench/results/20261206/local-rtx4090-24gb.json)). |
| **TenzzaDB `auto` — AMD Instinct MI300X 192 GB (`gfx942`, ROCm 7.2.4, Warm / Genuine Cold Disk)** | **6.058 s** / **18.670 s** | **117.51 / 265.21 ms** | **0.280 s** / **0.283 s** | **5.87 / 5.94 ms** | 43/43 DuckDB 1.3.0 Oracle PASS on both warm OS cache and genuine `drop_caches=3` NVMe-to-HBM3. |
| **ClickHouse `26.12.1.1868` (Same machine as RTX 4090, 32 logical cores, Warm OS Page Cache)** | 9.073 s | 73.20 ms | 6.780 s | 49.14 ms | Same-machine reference ([JSON](../benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json)): TenzzaDB RTX 4090 **34.5× faster** hot total (`standard_gap = 0.2408`). |
| Upstream ClickBench References (`intent-gizmosql`, `elosdb`, `Sirius` GH200 / H100) | — | — | 0.519 / 0.584 / 1.075 / 1.499 s | — | Upstream ClickBench leaderboard references. |

### 2.2 Upstream `ClickBench/random/` (`20261112`, 100M Rows) Head-to-Head vs ClickHouse

Validated artifact: [`benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json`](../benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json) (30 unseen LLM SQL queries × 3 repeats × 4 concurrent workers = 90 executions):

| Engine | Wall Time (s) | Executions | `standard_gap` | `random_gap` | Widening (`random / std`) | Verdict |
|---|---:|---|---:|---:|---:|---|
| **TenzzaDB (`mode="auto"`, RTX 4090)** | **31.054 s** | **90/90 ok** | — | — | — | 0 errors / timeouts / restarts / crashes |
| **vs ClickHouse `26.12.1.1868` (32 logical cores)** | 49.379 s | 90/90 ok | **0.2408** | **0.4213** (**2.37× faster** GM) | **1.75× <= 2.0×** | **Production PASS (`level = "production"`)**; TenzzaDB **1.59× faster** wall time, wins 23/30 queries |

### 2.3 Same-Workstation Re-Run on `main` (`42b85c2`, `2026-12-28`)

Validated artifact: [`benchmarks/clickbench/results/20261228/random-vs-clickhouse-local-rtx4090.json`](../benchmarks/clickbench/results/20261228/random-vs-clickhouse-local-rtx4090.json) (`run_random_vs_clickhouse.py --validate-report` exit `0`). Same RTX 4090 workstation, same 99,997,497-row dataset, ClickHouse `26.12` with default (32-thread) settings, TenzzaDB `mode="auto"` over HTTP/TSV with full row serialization:

| Workload | TenzzaDB (RTX 4090) | ClickHouse (32 threads) | Result |
|---|---:|---:|---|
| ClickBench 43Q hot total (`min(try2, try3)`) | **0.307 s** | 7.321 s | **23.8× faster** (`standard_gap = 0.2696`) |
| `ClickBench/random/` 30Q × 3 × 4 workers, wall time | **21.664 s** | 51.517 s | **2.38× faster**, 90/90 ok on both |
| `ClickBench/random/` shifted geomean | — | — | **3.01× faster** (`random_gap = 0.3323`), wins 28/30 |
| Widening (`random_gap / standard_gap`) | — | — | **1.23× <= 2.0×** -> **Production PASS** |

The ClickBench cold total on this WSL2 workstation (23.4 s vs 9.75 s for ClickHouse) is not a genuine cold-disk measurement because WSL2 cannot drop the OS page cache; see §2.1 for `drop_caches=3` cloud cold runs. Two random queries remain slower than ClickHouse (`q002` 0.30×, `q014` 0.35×) and are tracked as general-operator performance work.

---

## 3. Measurement Integrity Rules

1. **Full Provenance**: Record exact GPU/VRAM, CPU/RAM, CUDA/ROCm driver version, DuckDB version (`1.3.0`), row count, and `drop_caches` status (`true` on privileged Linux vs `false` on WSL2/unprivileged containers).
2. **Untuned Default Format**: Benchmarks run with `"tuned": "no"`, `.tzdb` `flags=0x0`, `emit_agg_stats=false`, zero query-result caching, and full untruncated TSV row serialization.
3. **Independent Oracle**: Correctness verification uses a separate stock DuckDB 1.3.0 connection (`benchmarks/clickbench/verify_oracle.py`).
4. **Archived Historical Reports**: Official ClickBench JSONs live under `benchmarks/clickbench/results/`, and schema-versioned engineering reports live under `docs/benchmarks/`.
