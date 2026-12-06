# TenzzaDB

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![CI](https://github.com/TenzzaLab/TQEX/actions/workflows/ci.yml/badge.svg)](https://github.com/TenzzaLab/TQEX/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![DuckDB](https://img.shields.io/badge/DuckDB-1.3.0-yellow.svg)](requirements.txt)

**TenzzaDB *(formerly TQEX)* is a general-purpose, open-source GPU analytical SQL engine built on DuckDB 1.3.0 + Oracle-verified Two-Tier Kernel Fusion + Kernel Selection Optimizer + Compressed Adaptive GPU Column Store (NVIDIA CUDA & AMD ROCm).**

[简体中文](README.zh-CN.md) · [Colab Quickstart](notebooks/tqex_gpu_quickstart.ipynb) · [Operator Support Matrix](docs/operator-support-matrix.md) · [Extending Kernels](docs/extending-kernels.md) · [Architecture](docs/architecture.md) · [SQL Interface](docs/sql-interface.md) · [Benchmarks](docs/benchmarks.md) · [Contributing](CONTRIBUTING.md)

This English README is the authoritative source of truth. [README.zh-CN.md](README.zh-CN.md) is an optional Chinese translation. *(Internal package, DuckDB extension, C ABI, and telemetry identifiers retain the `tqex` prefix for compatibility, and both `tenzza` and `tqex` console entrypoints invoke the same CLI.)*

TenzzaDB accepts arbitrary standard SQL over DuckDB tables and Parquet-backed databases. DuckDB 1.3.0 handles SQL parsing, binding, catalog metadata, logical optimization, and transparent CPU fallback. For every supported query, TenzzaDB lowers the optimized logical plan into one childless `PhysicalTqexExecution` backed by **Two-Tier Kernel Fusion** (M:N over general SQL operators) and **Cold-Run Compressed GPU Execution (`P0 + P1 + P2`)**:

- **Tier 1 (`fused`) — Coarse-Grained AOT TileLang & Compressed GPU Column-Store Kernels**: 25 AOT-compiled TileLang kernels (CUDA `.cu` + AMD ROCm `.hip`, zero runtime Python/TVM dependency) and **21** resident GPU column-store operators (**41** C ABI symbols) executing directly over VRAM-resident compressed **`COL_FIXED_COMP`** (`Constant`, `RLE` with `!seg_has_null` guard, 4-mode `BitPacking`, `Uncompressed`; Tier A direct/RLE + Tier B GPU warp-unpack / 2M-tile streaming), **`COL_VARCHAR_NATIVE_COMP`** (`LocalDict` with GPU-precomputed weights, register-only early-exit `FSST` with separate byte `STRLEN` vs UTF-8 `LENGTH`, backwards in-block `Uncompressed`), and per-RowGroup **`GpuSparseRgCache`** — fed by `< 1 ms` zero-pin `RowGroupPruner`, predicate-first late materialization, and a pre-warmed `4 × 32 MiB` `PinnedRingPool` with zero LibTorch overhead.
- **Tier 2 (`tcr_pipeline`) — Fine-Grained Composable TCR Operators & Stage Graphs**: Composable native operators (persistent hash joins, exact 128-bit `DECIMAL`, composite 1–8 key grouping, multi-hash stage graphs) covering complex multi-join workloads on both GPU and CPU.
- **Whole-Query Engine Selection, `--mode auto` GPU Subtree Pushdown & White-Box Observability**: Whole-query supported SQL runs completely in TenzzaDB (`native_physical_children = 0`); under `--mode auto`, complex queries (CTEs, Window functions, `UNION ALL`, `INTERSECT`, `JOIN`, `HAVING`) also offload eligible `>= 100K`-row read-only leaf aggregations/Top-N onto the unified `COL_FIXED_COMP` GPU column store via childless `LogicalTqexSubtree` / `PhysicalTqexSubtree` (`subtree_grouped_fixed_multi_agg`, fail-safe CPU fallback), while unsupported shapes run seamlessly on DuckDB 1.3.0 (`duckdb_fallback`). `--show-status`, the unchanged 72-column `tqex_hook_status()`, and the dedicated 7-column `tqex_storage_stats()` expose exact `kernel_tier`, `operator_family`, RowGroup pruning, compressed layout, and VRAM LRU residency telemetry on every execution.

---

## Quickstart (Zero to Query)

TenzzaDB is currently distributed as a source-only Python package (`tqex`, installing both `tenzza` and `tqex` CLIs) plus native C++20 / CUDA / ROCm / DuckDB 1.3.0 extension (`tqex_planner.duckdb_extension`). Use Linux, Python 3.11+, a C++20 compiler, and a CUDA or AMD ROCm toolchain for GPU builds (or pass `CPU=1` for a CPU-only build):

```bash
# 1. Create .venv, install pinned dependencies + editable `tenzza` / `tqex` CLIs, and clone pinned DuckDB v1.3.0 sources
make setup
# (CPU-only hosts: `make setup CPU=1`)

# 2. Build the native GPU/CPU library (auto-detects local GPU SM arch) and DuckDB extension
make build
```

Load any Parquet file, CSV, or SQL table into a checkpointed DuckDB database and query it directly on GPU via `.venv/bin/tenzza sql` (or `.venv/bin/tqex sql`; pass `--read-only` to enable P0+P1+P2 cold+hot compressed GPU execution and VRAM column-store residency):

```bash
# Create an arbitrary non-benchmark `events` table in analytics.duckdb
.venv/bin/python - <<'PY'
import duckdb
con = duckdb.connect("analytics.duckdb", config={"threads": "4"})
con.execute("""
CREATE OR REPLACE TABLE events AS
SELECT
    CAST(i AS BIGINT) AS event_id,
    CAST(i % 16 AS INTEGER) AS region_id,
    CAST((i * 37) % 10000 AS BIGINT) AS amount,
    CASE WHEN i % 4 = 0 THEN 'https://shop.example.com/checkout/cart'
         WHEN i % 4 = 1 THEN 'https://shop.example.com/checkout/pay'
         ELSE 'https://docs.example.com/guide' END AS url
FROM range(200000) t(i);
CHECKPOINT;
""")
con.close()
PY

# Execute standard SQL on GPU and inspect white-box kernel_tier + operator_family telemetry
.venv/bin/tenzza sql \
  --database analytics.duckdb \
  --mode auto \
  --device cuda:0 \
  --read-only \
  --show-status \
  --query "SELECT url, COUNT(*) AS hits FROM events WHERE url LIKE '%checkout%' GROUP BY url ORDER BY hits DESC LIMIT 5"
```

Query results print to `stdout` (`table`, `csv`, or `json`), while `--show-status` writes the JSON telemetry snapshot to `stderr` (excerpt):

```json
{
  "requested_mode": "auto",
  "selected_engine": "tqex",
  "support_code": "SUPPORTED",
  "kernel_tier": "fused",
  "operator_family": "filtered_string_contains_grouped_agg",
  "native_physical_children": 0,
  "cpu_fallback_executions": 0
}
```

Inspect compressed GPU storage layout, RowGroup pruning, fail-closed fallback counts, and live VRAM residency inside any Python / SQL session with `tqex_storage_stats()` (never wipes `tqex_hook_status()`):

```python
from tqex import connect

with connect("analytics.duckdb", mode="auto", device="cuda:0", read_only=True) as con:
    rows = con.execute(
        "SELECT url, COUNT(*) AS hits FROM events WHERE url LIKE '%checkout%' "
        "GROUP BY url ORDER BY hits DESC LIMIT 5"
    ).fetchall()
    storage = con.execute("SELECT * FROM tqex_storage_stats()").fetchone()
    # (rg_pruned, rg_loaded, col_layout, compressed_segs_loaded,
    #  rg_scan_fallback_count, eviction_count, resident_bytes)
    print(rows, storage)
```

### External User Ad-Hoc CLI Boundary

- **Read-only checkpointed `.duckdb` tables (`--read-only` after `CHECKPOINT`)** — created from Parquet, CSV, or SQL — automatically receive full **P0 + P1 + P2** cold+hot compressed GPU acceleration (`RowGroupPruner`, `GpuSparseRgCache`, `COL_FIXED_COMP`, `COL_VARCHAR_NATIVE_COMP`, and unified `LogicalTqexSubtree`) via `.venv/bin/tenzza sql` / `.venv/bin/tqex sql`.
- **Direct `read_parquet(...)` queries** and **writable / uncheckpointed `.duckdb` tables** (opened without `--read-only`, or after `INSERT`/`UPDATE`/`DELETE` without `CHECKPOINT`) **fail closed cleanly** to standard execution (`tcr_pipeline` / streaming / DuckDB CPU under `--mode auto`) with **zero errors and zero stale cache** (`col_layout = 'COL_ABSENT'`, `resident_bytes = 0`). Direct Parquet/Vortex GPU decoding and writable-table incremental cache invalidation are tracked on the [P3 Roadmap](docs/roadmap.md).

On CPU-only hosts, run `.venv/bin/tenzza sql --database analytics.duckdb --mode tqex-hybrid --device cpu --read-only --show-status --query "..."` (or `--mode auto` for automatic DuckDB fallback on unsupported SQL shapes). `.venv/bin/tenzza sql`, `.venv/bin/tqex sql`, and `.venv/bin/python -m tqex sql` all invoke the identical CLI; `tqex.connect()` auto-discovers the repo build or reads `TQEX_DUCKDB_EXTENSION`.

### Zero-Install Google Colab Quickstart

Try TenzzaDB on a Colab T4, L4, or A100 GPU with zero local setup using [notebooks/tqex_gpu_quickstart.ipynb](notebooks/tqex_gpu_quickstart.ipynb).

---

## Architecture at a Glance

```text
Standard SQL / SQL File / Python API (`tqex.connect`)
                         |
                         v
      DuckDB 1.3.0 (Parser -> Binder -> Catalog -> Logical Optimizer)
                         |
                         v
      TenzzaDB Optimizer Hook & Kernel Selection Optimizer
          |                                       |
          v                                       v
  DuckDB 1.3.0 CPU (+ optional      Childless PhysicalTqexExecution
  PhysicalTqexSubtree GPU leaves    (0 DuckDB physical children, 0 fallback)
  under `--mode auto`)                   |                          |
                                         v                          v
                           Tier 1: `fused`            Tier 2: `tcr_pipeline`
                      P0 RowGroupPruner + P1         Composable TCR / ATen ops,
                      4x32 MiB PinnedRingPool +      AST-driven Joins & Stage Graphs
                      AOT TileLang (.cu / .hip) +    (CUDA, AMD ROCm, CPU)
                      Compressed GPU Column Store
                      (COL_FIXED_COMP 2-Tier,
                       COL_VARCHAR_NATIVE_COMP,
                       GpuSparseRgCache)
```

Read [Architecture](docs/architecture.md) for the full design (including the P0+P1+P2 cold-run compressed GPU stack, single-instance `FastGpuColumnStoreAPI()`, and lock-free `Store().mu` LRU invariants) and [Operator Support Matrix](docs/operator-support-matrix.md) for 1-to-1 coverage of all 21 resident GPU operators (41 `GpuColumnStoreAPI` C ABI symbols), the DuckDB 1.3.0 compression encoding matrix, `tqex_storage_stats()`, `LogicalTqexSubtree` leaf pushdown, 25 AOT TileLang kernels, streaming fused dispatchers, and `NativePlanKind` pipelines.

### Execution Modes

| Mode | Whole-Query Owner | Behavior |
|---|---|---|
| `auto` *(default)* | TenzzaDB or DuckDB | Lowers supported SQL to childless `PhysicalTqexExecution` (`fused` with P0+P1+P2 compressed GPU execution on `--read-only` checkpointed tables, or `tcr_pipeline`); for complex queries declined by whole-query lowering (CTE / Window / `UNION ALL` / `INTERSECT` / `JOIN` / `HAVING`), offloads eligible `>= 100K`-row read-only leaf aggregations/Top-N to GPU via childless `PhysicalTqexSubtree` (`subtree_grouped_fixed_multi_agg`, fail-safe CPU fallback), otherwise executes seamlessly on DuckDB 1.3.0 (`duckdb_fallback`). |
| `tqex-gpu` | TenzzaDB (GPU only) | Enforces strict whole-query ownership on CUDA or AMD ROCm (`cuda:N`, childless `PhysicalTqexExecution`); never silently downgrades to CPU. |
| `tqex-hybrid` | TenzzaDB (GPU or CPU) | Executes a childless whole-query native plan on the selected GPU or CPU backend. Multi-fragment GPU-to-GPU / CPU-GPU join & window exchange remains on the [roadmap](docs/roadmap.md) (not yet claimed as implemented). |
| `duckdb` | DuckDB 1.3.0 | Runs the untouched DuckDB CPU plan (also used as the independent SQL correctness oracle). |

---

## Multi-Workload Verification & Performance

TenzzaDB is verified across arbitrary schemas, randomized differential fuzzing, TPC-H, full-scale 100M-row ClickBench, and unseen LLM-generated `ClickBench/random/` queries with **zero** custom `TQEX_*` tuning environment variables (`"tuned": "no"`):

| Workload / Suite | Scope & Oracle Verification | Measured Results / Status |
|---|---|---|
| **Ad-Hoc Parquet / DuckDB SQL** | Arbitrary user schemas via `tenzza sql` / `tqex sql --show-status` + `tqex_storage_stats()` (`test/test_sql_cli.py`) | Exact match vs DuckDB 1.3.0; verifies `fused` (`COL_FIXED_COMP` / `COL_VARCHAR_NATIVE_COMP`, `rg_scan_fallback_count == 0`), `subtree_grouped_fixed_multi_agg`, `tcr_pipeline`, `duckdb_fallback`, direct `read_parquet(...)` & writable uncheckpointed fail-closed safety |
| **Random Schema & SQL Differential Fuzzer** | Randomized non-benchmark table/column names, mixed types, NULLs, UTF-8, URLs & 200K GPU subtree suites (`test/test_random_sql_fuzz.py`) | Zero oracle mismatches with `require_native=True` (and `mode="auto"` subtree pushdown) across CPU CI and GPU runs |
| **TPC-H SF1 (22 / 22 Queries)** | Full 22-query canonical suite via AST-driven joins & stage graphs (`test_workloads/tpch/verify_tpch.py`) | **22/22 PASS** on GPU (`--require-native`, Run 2 `2026-12-06`) and `tqex-hybrid` (0 oracle mismatches, 0 fallbacks, 0 children); SF0.01 CPU CI **22/22 PASS** |
| **ClickBench 100M Official Protocol (43 / 43 Queries, `2026-12-06`)** | Official 99,997,497-row `hits` table via real `benchmarks/clickbench/` HTTP/TSV lifecycle (per-query restart), default `mode="auto"`, `"tuned": "no"` (zero `TQEX_*` tuning), validated by upstream `ClickBench/validate-results.py` ([RTX 4090 JSON](benchmarks/clickbench/results/20261206/local-rtx4090-24gb.json), [SOTA report](docs/benchmarks/2026-12-06-clickbench-100m-gpu-sota-hot-run.md)) | **Local NVIDIA RTX 4090 24 GB (`sm_89`, CUDA 13.1, Warm OS page cache / `drop_caches=false`)**: Cold **`8.1018 s`** (`125.88 ms` geomean — **12.08× faster** than Run 1 `97.884 s`, beating same-machine 32-core ClickHouse Cold `9.073 s` / Run 1 `9.323 s`), Hot **`0.1966 s`** (`4.24 ms` geomean — **34.5×** faster hot than 32-core ClickHouse `6.780 s`, **2.64×** faster than ClickBench All-Track #1 `intent-gizmosql` `0.519 s`, **5.47×** faster than SiriusDB GH200 `1.076 s`), **43/43 live DuckDB 1.3.0 Oracle PASS**, **43/43 `FAST_ONLY`**, 0 fallbacks / 0 children / 0 cache / 0 seg fallbacks (`24.64 GB` DB). **Persistent-mode 43Q (24 GB VRAM)**: Cold **`2.3225 s`**, Hot **`0.2499 s`** (`4.96 ms` geomean), peak `17.2 GB` VRAM, 14 clean LRU evictions, **0 OOM**. **Cloud AMD Instinct MI300X 192 GB HBM3 (`gfx942`, ROCm 7.2.4, `/root/hits.db`, 43/43 live Oracle PASS, 43/43 `FAST_ONLY`, 0 fallbacks / 0 seg fallbacks)**: Warm OS page cache (`drop_caches=false`) Cold **`6.058 s`** (`117.51 ms`, **18.7×** vs pre-compression `112.996 s`) / Hot **`0.280 s`** (`5.87 ms`); **Genuine Cold Disk** (`drop_caches=true` before EVERY query, true NVMe-to-HBM3) Cold **`18.670 s`** (`265.21 ms`, **6.1×** vs `112.996 s`) / Hot **`0.283 s`** (`5.94 ms`); ROCm automated test suite **23/23 PASS** (`rocm:0`). |
| **Upstream `ClickBench/random/` (`20261112`, 100M Rows) vs ClickHouse (`2026-12-06`)** | 30 unseen LLM SQL queries × 3 repeats × 4 concurrent workers = 90 executions ([validated report](benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json), `--validate-report` OK) | **TenzzaDB (`31.054 s`, `90/90 ok`, 0 restarts/crashes/timeouts)** beats **same-machine 32-core `ClickHouse 26.12.1.1868` (`49.379 s`)** by **`1.59×` wall time** and **`2.37×` shifted geomean** (`standard_gap = 0.2408`, **`random_gap = 0.4213`**, winning **23/30 queries**, up to **20.6×** on `q022`), **`widening = 1.75× <= 2.0×` -> `level = "production"` (`production_passes = true`)** |

> **Cold-Run Benchmark Methodology Note (`drop_caches=false` vs `drop_caches=true`)**: Unprivileged WSL2 and container environments cannot write `/proc/sys/vm/drop_caches` (`drop_caches=false`), so cold-run timings (`r[0]`) on WSL2 RTX 4090 (`8.1018 s` restart / `2.3225 s` persistent) and MI300X Warm OS page cache (`6.058 s`) measure cold process + cold GPU VRAM load with warm OS page cache, whereas privileged native Linux hosts (`drop_caches=true`, e.g., MI300X `sync && echo 3 > /proc/sys/vm/drop_caches` before **every** query: `18.670 s`) flush OS page caches to measure end-to-end NVMe-to-HBM3 cold runs. Every committed benchmark report records `drop_caches` status explicitly.

See [Benchmark Methodology & Multi-Workload Verification](docs/benchmarks.md) and [benchmarks/clickbench/README.md](benchmarks/clickbench/README.md) for full reproduction commands, Colab A100 baseline history, and oracle validation.

---

## Project Layout

```text
TQEX/                         # TenzzaDB repository
├── Makefile                  # One-command setup, build, lint, test, bench-clickbench, clean
├── tqex/                     # Public Python SQL API (`tqex.connect`) and `tenzza` / `tqex` CLIs
├── duckdb_extension/           # DuckDB 1.3.0 optimizer hook, AST lowerer, childless executor
│   └── src/tqex/execution/     # Segment reader, RowGroupPruner, tqex_storage_stats, GPU loaders & fast paths
├── native/                     # C++20 / CUDA / AMD ROCm HIP operators, C ABI, AOT TileLang
│   ├── include/                # Device-neutral C ABI headers (zero LibTorch/DuckDB exposure)
│   ├── src/                    # PinnedRingPool, compressed GPU column store, HIP/CUDA kernels, ATen TCR ops
│   └── tilelang/               # TileLang PrimFuncs, dual-backend generator & kernel tests
├── benchmarks/clickbench/      # Drop-in ClickHouse/ClickBench suite, tie-aware oracle & random harness
├── notebooks/                  # Google Colab GPU quickstart notebook
├── scripts/ci/                 # Anti-hack, ROCm portability, and TileLang codegen sync guards
├── test/                       # Contract, CLI, CI guard, thread-cap, fuzz & ClickBench suite tests
├── test_workloads/clickbench/  # ClickBench SQL/C ABI integration & unit test suites
├── test_workloads/tpch/        # Canonical TPC-H dbgen, 22 SQL queries, oracle & stage-graph tests
├── docs/                       # Architecture, support matrix, kernel guide, SQL, benchmarks, roadmap
├── legacy/                     # Archived pre-native Python engine prototype (not imported by active code)
└── third_party/                # Pinned DuckDB v1.3.0 & extension-ci-tools checkouts
```

---

## Development & Verification

```bash
# Run anti-hack, AMD ROCm portability, and TileLang codegen sync guards
make lint

# Run C++23 forward-compatibility canary build (warning-clean)
make -C native canary-cxx23

# Run native C ABI tests and core Python verification suites
make test

# Run bounded ClickBench suite smoke (or pass DB=<path.duckdb> for full verification)
make bench-clickbench
```

Want to add a new fused GPU kernel? Follow the step-by-step guide in [docs/extending-kernels.md](docs/extending-kernels.md) and read [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Documentation & Community

- [Documentation Index](docs/README.md)
- [Operator Support Matrix](docs/operator-support-matrix.md)
- [Extending Kernels Guide](docs/extending-kernels.md)
- [Architecture](docs/architecture.md)
- [SQL Interface](docs/sql-interface.md)
- [Benchmark Methodology & Results](docs/benchmarks.md)
- [Drop-In ClickBench Suite](benchmarks/clickbench/README.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Roadmap](docs/roadmap.md)
- [Legacy Python Engine Archive](legacy/README.md)
- [Contributing](CONTRIBUTING.md) · [Support](SUPPORT.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md) · [Citation](CITATION.cff)

TenzzaDB is maintained by TenzzaLab and licensed under the [Apache License 2.0](LICENSE).
