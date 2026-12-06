# TQEX

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![CI](https://github.com/TenzzaLab/TQEX/actions/workflows/ci.yml/badge.svg)](https://github.com/TenzzaLab/TQEX/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![DuckDB](https://img.shields.io/badge/DuckDB-1.3.0-yellow.svg)](requirements.txt)

**A general-purpose, open-source GPU analytical SQL engine built on DuckDB 1.3.0 + Oracle-verified Two-Tier Kernel Fusion + Kernel Selection Optimizer + Adaptive GPU Column Store (NVIDIA CUDA & AMD ROCm).**

[简体中文](README.zh-CN.md) · [Colab Quickstart](notebooks/tqex_gpu_quickstart.ipynb) · [Operator Support Matrix](docs/operator-support-matrix.md) · [Extending Kernels](docs/extending-kernels.md) · [Architecture](docs/architecture.md) · [SQL Interface](docs/sql-interface.md) · [Benchmarks](docs/benchmarks.md) · [Contributing](CONTRIBUTING.md)

This English README is the authoritative source of truth. [README.zh-CN.md](README.zh-CN.md) is an optional Chinese translation.

TQEX accepts arbitrary standard SQL over DuckDB tables and Parquet-backed databases. DuckDB 1.3.0 handles SQL parsing, binding, catalog metadata, logical optimization, and transparent CPU fallback. For every supported query, TQEX lowers the optimized logical plan into one childless `PhysicalTqexExecution` backed by **Two-Tier Kernel Fusion** (M:N over general SQL operators):

- **Tier 1 (`fused`) — Coarse-Grained AOT TileLang & Resident GPU Column-Store Kernels**: 25 AOT-compiled TileLang kernels (CUDA `.cu` + AMD ROCm `.hip`, zero runtime Python/TVM dependency) and 16 resident GPU column-store operators executing directly over VRAM-resident `COL_FIXED` (+ 64K-row ZoneMaps), automatic streaming `COL_VARCHAR_DICT`, and raw GPU-decoded FSST (`COL_VARCHAR_COMP`) with zero LibTorch overhead.
- **Tier 2 (`tcr_pipeline`) — Fine-Grained Composable TCR Operators & Stage Graphs**: Composable native operators (persistent hash joins, exact 128-bit `DECIMAL`, composite 1–8 key grouping, multi-hash stage graphs) covering complex multi-join workloads on both GPU and CPU.
- **Whole-Query Engine Selection & White-Box Observability**: Every query runs cleanly in TQEX (`native_physical_children = 0`) or falls back transparently to DuckDB 1.3.0 (`duckdb_fallback` under `--mode auto`). `--show-status` and the 72-column `tqex_hook_status()` expose exact `kernel_tier` and `operator_family` telemetry on every execution.

---

## Quickstart (Zero to Query)

TQEX is currently distributed as a source-only Python package plus native C++20 / CUDA / ROCm / DuckDB 1.3.0 extension. Use Linux, Python 3.11+, a C++20 compiler, and a CUDA or AMD ROCm toolchain for GPU builds (or pass `CPU=1` for a CPU-only build):

```bash
# 1. Create .venv, install pinned dependencies + editable `tqex` CLI, and clone pinned DuckDB v1.3.0 sources
make setup
# (CPU-only hosts: `make setup CPU=1`)

# 2. Build the native GPU/CPU library (auto-detects local GPU SM arch) and DuckDB extension
make build
```

Load any Parquet file or synthetic table into a checkpointed DuckDB database and query it directly on GPU via `.venv/bin/tqex sql` (pass `--read-only` to enable persistent GPU column-store residency across queries):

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
.venv/bin/tqex sql \
  --database analytics.duckdb \
  --mode tqex-gpu \
  --device cuda:0 \
  --read-only \
  --require-native \
  --show-status \
  --query "SELECT url, COUNT(*) AS hits FROM events WHERE url LIKE '%checkout%' GROUP BY url ORDER BY hits DESC LIMIT 5"
```

Query results print to `stdout` (`table`, `csv`, or `json`), while `--show-status` writes the JSON telemetry snapshot to `stderr` (excerpt):

```json
{
  "requested_mode": "tqex-gpu",
  "selected_engine": "tqex",
  "support_code": "SUPPORTED",
  "kernel_tier": "fused",
  "operator_family": "filtered_string_contains_grouped_agg",
  "native_physical_children": 0,
  "cpu_fallback_executions": 0
}
```

On CPU-only hosts, run `.venv/bin/tqex sql --database analytics.duckdb --mode tqex-hybrid --device cpu --read-only --show-status --query "..."` (or `--mode auto` for automatic DuckDB fallback on unsupported SQL shapes). Both `.venv/bin/tqex sql` and `.venv/bin/python -m tqex sql` invoke the same CLI; `tqex.connect()` auto-discovers the repo build or reads `TQEX_DUCKDB_EXTENSION`.

### Zero-Install Google Colab Quickstart

Try TQEX on a Colab T4, L4, or A100 GPU with zero local setup using [notebooks/tqex_gpu_quickstart.ipynb](notebooks/tqex_gpu_quickstart.ipynb).

---

## Architecture at a Glance

```text
Standard SQL / SQL File / Python API (`tqex.connect`)
                         |
                         v
      DuckDB 1.3.0 (Parser -> Binder -> Catalog -> Logical Optimizer)
                         |
                         v
       TQEX Optimizer Hook & Kernel Selection Optimizer
          |                                       |
          v                                       v
  DuckDB 1.3.0 CPU                   Childless PhysicalTqexExecution
  (`duckdb_fallback`)            (0 DuckDB physical children, 0 fallback)
                                     |                              |
                                     v                              v
                       Tier 1: `fused`                Tier 2: `tcr_pipeline`
                  AOT TileLang (.cu / .hip) +       Composable TCR / ATen ops,
                  Adaptive GPU Column Store         AST-driven Joins & Stage Graphs
                  (COL_FIXED + ZoneMap,             (CUDA, AMD ROCm, CPU)
                   COL_VARCHAR_DICT, FSST)
```

Read [Architecture](docs/architecture.md) for the full design and [Operator Support Matrix](docs/operator-support-matrix.md) for 1-to-1 coverage of all 16 resident GPU operators, 25 AOT TileLang kernels, streaming fused dispatchers, and `NativePlanKind` pipelines.

### Execution Modes

| Mode | Whole-Query Owner | Behavior |
|---|---|---|
| `auto` *(default)* | TQEX or DuckDB | Lowers supported SQL to childless `PhysicalTqexExecution` (`fused` or `tcr_pipeline`); otherwise executes seamlessly on DuckDB 1.3.0 (`duckdb_fallback`). |
| `tqex-gpu` | TQEX (GPU only) | Executes all relational compute on CUDA or AMD ROCm (`cuda:N`); never silently downgrades to CPU. |
| `tqex-hybrid` | TQEX (GPU or CPU) | Executes a childless native plan on the selected GPU or CPU backend. Multi-fragment CPU-GPU placement and bounded exchanges are active [roadmap](docs/roadmap.md) milestones (not yet claimed as implemented). |
| `duckdb` | DuckDB 1.3.0 | Runs the untouched DuckDB CPU plan (also used as the independent SQL correctness oracle). |

---

## Multi-Workload Verification & Performance

TQEX is verified across arbitrary schemas, randomized differential fuzzing, TPC-H, and full-scale 100M-row ClickBench with **zero** custom `TQEX_*` tuning environment variables (`"tuned": "no"`):

| Workload / Suite | Scope & Oracle Verification | Highlight / Status |
|---|---|---|
| **Ad-Hoc Parquet / DuckDB SQL** | Arbitrary user schemas loaded from Parquet via `tqex sql --show-status` (`test/test_sql_cli.py`) | Exact match vs DuckDB 1.3.0; verifies `fused`, `tcr_pipeline`, `duckdb_fallback`, and all 4 CLI recovery states |
| **Random Schema & SQL Differential Fuzzer** | Randomized non-benchmark table/column names, mixed types, NULLs, UTF-8, URLs (`test/test_random_sql_fuzz.py`) | Zero oracle mismatches with `require_native=True` across CPU CI and GPU runs |
| **TPC-H SF1 (22 / 22 Queries)** | Full 22-query canonical suite via AST-driven joins & stage graphs (`test_workloads/tpch/verify_tpch.py`) | **22/22 PASS** in both `tqex-gpu` and `tqex-hybrid`, 0 oracle mismatches, 0 fallbacks, 0 physical children |
| **ClickBench 100M (43 / 43 Queries)** | Official 99,997,497-row `hits` table, per-query restart Hot Run, 3-stage tie-aware oracle ([SOTA baseline report](docs/benchmarks/2026-12-06-clickbench-100m-gpu-sota-hot-run.md) & [drop-in suite](benchmarks/clickbench/README.md)) | Verified baseline: **0.225 s** total / **4.27 ms** shifted geomean on RTX 4090 24 GB; **0.308 s** / **5.56 ms** on Colab A100-80GB (43/43 PASS, 43/43 `FAST_ONLY`) — *post-refactor official-protocol & `ClickBench/random/` vs ClickHouse runs refresh in `benchmarks/clickbench/results/`* |

See [Benchmark Methodology & Multi-Workload Verification](docs/benchmarks.md) and [benchmarks/clickbench/README.md](benchmarks/clickbench/README.md) for reproduction commands, oracle validation, and hardware notes.

---

## Project Layout

```text
TQEX/
├── Makefile                    # One-command setup, build, lint, test, bench-clickbench, clean
├── tqex/                       # Public Python SQL API (`tqex.connect`) and `tqex` CLI
├── duckdb_extension/           # DuckDB 1.3.0 optimizer hook, AST lowerer, childless executor
│   └── src/tqex/execution/     # Resident GPU loaders, fused dispatchers, stage-graph runtime
├── native/                     # C++20 / CUDA / AMD ROCm HIP operators, C ABI, AOT TileLang
│   ├── include/                # Device-neutral C ABI headers (zero LibTorch/DuckDB exposure)
│   ├── src/                    # Resident GPU column store, HIP/CUDA kernels, ATen TCR ops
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

TQEX is maintained by TenzzaLab and licensed under the [Apache License 2.0](LICENSE).
