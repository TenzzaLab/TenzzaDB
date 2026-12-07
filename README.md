# TenzzaDB

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![CI](https://github.com/TenzzaLab/TQEX/actions/workflows/ci.yml/badge.svg)](https://github.com/TenzzaLab/TQEX/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![DuckDB](https://img.shields.io/badge/DuckDB-1.3.0-yellow.svg)](requirements.txt)

**TenzzaDB *(formerly TQEX)* is a general-purpose, open-source GPU analytical SQL engine built on DuckDB 1.3.0 + an Oracle-verified Three-Tier Execution Architecture + Pluggable Compressed Storage (`DuckDB`, `Parquet`, `Vortex`) + Declarative `KernelRegistry` + Multi-Stream `ScratchArenaPool` + Compressed Adaptive GPU Column Store (NVIDIA CUDA & AMD ROCm).**

[简体中文](README.zh-CN.md) · [Colab Quickstart](notebooks/tqex_gpu_quickstart.ipynb) · [Operator Support Matrix](docs/operator-support-matrix.md) · [Extending Kernels](docs/extending-kernels.md) · [Architecture](docs/architecture.md) · [SQL Interface](docs/sql-interface.md) · [Benchmarks](docs/benchmarks.md) · [Contributing](CONTRIBUTING.md)

This English README is the authoritative source of truth. [README.zh-CN.md](README.zh-CN.md) is an optional Chinese translation. *(Internal package, DuckDB extension, C ABI, and telemetry identifiers retain the `tqex` prefix for compatibility, and both `tenzza` and `tqex` console entrypoints invoke the same CLI.)*

TenzzaDB accepts arbitrary standard SQL over DuckDB tables, direct local Parquet files, and Linux Foundation Vortex (`VTXF`) files via `read_vortex(...)`. DuckDB 1.3.0 handles SQL parsing, binding, catalog metadata, logical optimization, and transparent CPU fallback. Unified bottom-up `FragmentPushdown` over `Fragment IR` and the declarative 1:M `KernelRegistry` map SQL operators across a zero-LibTorch **Three-Tier Execution Architecture**:

- **Tier 1 (`fused`) — Compressed-Domain Native Fast Kernels**: Operates directly on VRAM-resident compressed **`COL_FIXED_COMP`** (`Constant`, `RLE` with `!seg_has_null` guard, 4-mode `BitPacking`, `Uncompressed`; Tier A direct/RLE + Tier B GPU warp-unpack / 2M-tile streaming), **`COL_VARCHAR_NATIVE_COMP`** (`LocalDict` with GPU-precomputed weights, register-only early-exit `FSST` distinguishing byte `STRLEN` vs UTF-8 `LENGTH`, backwards in-block `Uncompressed`), and per-RowGroup **`GpuSparseRgCache`** — fed by pluggable storage (`DuckDBSegmentAdapter`, `ParquetDirectAdapter`, `VortexDirectAdapter`), `AsyncIoTransport` (`gds`/`io_uring`/`pread`), two-layer cascaded GPU block decompression (`gpu_codec.hip`: `SNAPPY`/`LZ4_RAW`/optional `libnvcomp.so`), `< 1 ms` zero-pin `RowGroupPruner`, `4 × 32 MiB` `PinnedRingPool`, and multi-stream `ScratchArenaPool` (`K = 4..8` Fast/Heavy slots + Single-Flight coalescing) with zero LibTorch linkage.
- **Tier 2 (`fused`) — Declarative TileLang AOT Fused Templates & Bytecode/Micro-Tile Expr Engine**: **28** AOT-compiled TileLang kernels (CUDA `.cu` + AMD ROCm `.hip`, zero runtime Python/TVM dependency), 4-variant GPU `Expr Engine` (`E1` algebraic/RLE/dict lift, `E2` AOT conditional-affine/temporal/decimal, `E3` `< 2 KB` 64-bit register bytecode VM with 3-valued `valid_mask` & `VARCHAR` slices, `E4` 64K-row `< 4 MiB` L2 micro-tile for `INT128`/`DECIMAL(38,s)`), and 5-layer GPU `String Engine` (`S1..S5`, including TCR contiguous Head+Tail/`bucketize`/multi-`%` `Step-Like` and Base-257 7-byte exact radix).
- **Tier 3 (`tcr_pipeline`) — Zero-LibTorch Native TCR Primitives & Composable RA on CUB/rocPRIM**: 10 zero-copy GPU primitives (`native/tcr/tcr_primitives_{core,adv}.hip`), 9-variant `GroupBy` (`A0..A8` incl. tight-VRAM streaming `A5`), 6-variant `Complex Join` (`J1..J6`, all 8 SQL join kinds, 1..16 mixed keys across heterogeneous string encodings, zero-mat `Probe -> Expr -> Agg`), unbounded multi-key GPU `Sort`, native `TcrWindow` (3 framing modes + fail-closed clauses), and exact bag/set `TcrSetOps` — all inside zero-LibTorch `libtqex_rocm_fast.so` (legacy ATen/LibTorch remains frozen strictly for CPU-only CI and reference oracle parity).
- **Observability, Zero-GIL Concurrency & Autonomous Kernel Evolution**: 73-column `tqex_hook_status()` (additive column 73 **`physical_variant`**), race-free connection-local 9-column **`tqex_storage_stats()`** (`storage_backend`, `io_transport`, `rg_pruned`, `rg_loaded`, etc. merged into `tenzza sql --show-status`), a zero-GIL C++ multi-threaded HTTP/TSV server (`native/server/tenzza_http_server.cpp`, `make build-server`), 3-Level SQL Generator + Zeller `ddmin` Minimizer (`verification/`), and the **SkySynth 5-Role `tenzza-evolve`** skill (`.agents/skills/tenzza-evolve/SKILL.md` + trusted-base `scripts/evolve/verify_candidate.py`).

---

## Quickstart (Zero to Query)

TenzzaDB is currently distributed as a source-only Python package (`tqex`, installing both `tenzza` and `tqex` CLIs) plus native C++20 / CUDA / ROCm / DuckDB 1.3.0 extension (`tqex_planner.duckdb_extension`) and C++ HTTP server (`tenzza_http_server`). Use Linux, Python 3.11+, a C++20 compiler, and a CUDA or AMD ROCm toolchain for GPU builds (or pass `CPU=1` for a CPU-only build):

```bash
# 1. Create .venv, install pinned dependencies + editable `tenzza` / `tqex` CLIs, and clone pinned DuckDB v1.3.0 sources
make setup
# (CPU-only hosts: `make setup CPU=1`)

# 2. Build the native GPU/CPU library (auto-detects local GPU SM arch), DuckDB extension, and C++ HTTP server
make build
```

Load any Parquet file, CSV, or SQL table into a checkpointed DuckDB database (or query `.parquet` / `.vortex` directly) and execute standard SQL on GPU via `.venv/bin/tenzza sql` (or `.venv/bin/tqex sql`; pass `--read-only` to enable persistent compressed GPU column-store residency):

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

# Execute standard SQL on GPU and inspect white-box kernel_tier, physical_variant & storage telemetry
.venv/bin/tenzza sql \
  --database analytics.duckdb \
  --mode auto \
  --device cuda:0 \
  --read-only \
  --show-status \
  --query "SELECT url, COUNT(*) AS hits FROM events WHERE url LIKE '%checkout%' GROUP BY url ORDER BY hits DESC LIMIT 5"
```

Query results print to `stdout` (`table`, `csv`, or `json`), while `--show-status` writes the 73-column JSON status snapshot merged with `tqex_storage_stats()` (`storage_backend`, `io_transport`, `rg_pruned`, `rg_loaded`) to `stderr` (excerpt):

```json
{
  "requested_mode": "auto",
  "selected_engine": "tqex",
  "support_code": "SUPPORTED",
  "kernel_tier": "fused",
  "operator_family": "filtered_string_contains_grouped_agg",
  "physical_variant": "str.s3_contains_grouped",
  "native_physical_children": 0,
  "cpu_fallback_executions": 0,
  "storage_backend": "duckdb",
  "io_transport": "pread",
  "rg_pruned": 0,
  "rg_loaded": 2
}
```

Inspect compressed GPU storage layout, RowGroup pruning, pluggable backend/transport, fail-closed fallback counts, and live VRAM residency inside any Python / SQL session with `con.storage_stats()` / `tqex_storage_stats()` (never wipes `tqex_hook_status()`):

```python
from tqex import connect

with connect("analytics.duckdb", mode="auto", device="cuda:0", read_only=True) as con:
    rows = con.execute(
        "SELECT url, COUNT(*) AS hits FROM events WHERE url LIKE '%checkout%' "
        "GROUP BY url ORDER BY hits DESC LIMIT 5"
    ).fetchall()
    status = con.status()
    storage = con.storage_stats()
    # storage keys: rg_pruned, rg_loaded, col_layout, compressed_segs_loaded,
    # rg_scan_fallback_count, eviction_count, resident_bytes, storage_backend, io_transport
    print(rows, status["physical_variant"], storage)
```

### External User Ad-Hoc CLI & Storage Boundary

- **Read-only checkpointed `.duckdb` tables (`--read-only` after `CHECKPOINT`)** receive full compressed GPU acceleration (`RowGroupPruner`, `GpuSparseRgCache`, `COL_FIXED_COMP`, `COL_VARCHAR_NATIVE_COMP`, and unified `FragmentPushdown`).
- **Direct local `.parquet` (`read_parquet(...)`) and `.vortex` (`read_vortex(...)`) files** execute through `ParquetDirectAdapter` (with GPU `SNAPPY`/`LZ4_RAW`/`libnvcomp` decompression and `< 1 ms` Footer/ColumnIndex pruning) and `VortexDirectAdapter` (native Linux Foundation `VTXF` FastLanes + FSST) with strict fail-closed guards on remote FS, encrypted, or nested schemas.
- **Writable / uncheckpointed `.duckdb` tables** (opened without `--read-only`, or after DML writes without `CHECKPOINT`) fail closed cleanly to standard execution with zero stale VRAM cache (`col_layout = 'COL_ABSENT'`, `resident_bytes = 0`).

On CPU-only hosts, run `.venv/bin/tenzza sql --database analytics.duckdb --mode tqex-hybrid --device cpu --read-only --show-status --query "..."` (or `--mode auto` for automatic DuckDB fallback). `.venv/bin/tenzza sql`, `.venv/bin/tqex sql`, and `.venv/bin/python -m tqex sql` invoke the identical CLI; `tqex.connect()` auto-discovers the repo build or reads `TQEX_DUCKDB_EXTENSION`.

### Zero-Install Google Colab Quickstart

Try TenzzaDB on a Colab T4, L4, or A100 GPU with zero local setup using [notebooks/tqex_gpu_quickstart.ipynb](notebooks/tqex_gpu_quickstart.ipynb).

---

## Architecture at a Glance

```text
Standard SQL / `tenzza sql` CLI / Python API / Zero-GIL C++ `tenzza_http_server`
                                     |
                                     v
       DuckDB 1.3.0 (Parser -> Binder -> Catalog -> Logical Optimizer)
                                     |
                                     v
     Unified Fragment IR + Bottom-Up FragmentPushdown + 1:M KernelRegistry
                |                                        |
                v                                        v
     DuckDB 1.3.0 CPU (+ optional             Childless Whole-Query Root
     PhysicalGpuFragment{Source,Operator}     (0 DuckDB children, 0 fallback)
     under `--mode auto`)                                |
                                                         v
     Pluggable CompressedStorageSource (DuckDB / Parquet / Vortex) + AsyncIoTransport
       + gpu_codec.hip (SNAPPY/LZ4/libnvcomp) + Multi-Stream ScratchArenaPool (K=4..8)
            |                                 |                                |
            v                                 v                                v
     Tier 1 (`fused`)                  Tier 2 (`fused`)              Tier 3 (`tcr_pipeline`)
  Compressed-Domain Fast            28 AOT TileLang (.cu/.hip)     Zero-LibTorch Native TCR
  (COL_FIXED_COMP, FSST/Dict,       + Expr E2/E3 VM/E4 MicroTile   (10 CUB/rocPRIM primitives,
   GpuSparseRgCache, S1/S4/S5,      + String S2 Flat / S3 Radix257  A4..A6, J2/J3/J5/J6, Sort,
   E1, A0..A3/A7/A8, J1/J4)                                         TcrWindow, TcrSetOps)
```

Read [Architecture](docs/architecture.md) for the full design and [Operator Support Matrix](docs/operator-support-matrix.md) for 1-to-1 coverage of all 9 documented public C ABI headers, 28 AOT TileLang kernels, DuckDB/Parquet/Vortex storage encodings, 9-column `tqex_storage_stats()`, 73-column `tqex_hook_status()` (`physical_variant`), 10 `LogicalOpClass`es, `S1..S5`, `E1..E4`, `A0..A8`, `J1..J6`, GPU `Sort`, `TcrWindow`, and `TcrSetOps`.

### Execution Modes

| Mode | Whole-Query Owner | Behavior |
|---|---|---|
| `auto` *(default)* | TenzzaDB or DuckDB | Lowers supported SQL to a childless whole-query root across Tiers 1–3; for complex queries declined by whole-query lowering, unified bottom-up `FragmentPushdown` offloads eligible leaf sources (`PhysicalGpuFragmentSource`) and streaming GPU fragment operators (`PhysicalGpuFragmentOperator`), otherwise executes seamlessly on DuckDB 1.3.0 (`duckdb_fallback`). |
| `tqex-gpu` | TenzzaDB (GPU only) | Enforces strict whole-query ownership on CUDA or AMD ROCm (`cuda:N`, zero-LibTorch `libtqex_rocm_fast.so`, `native_physical_children == 0`); never silently downgrades to CPU. |
| `tqex-hybrid` | TenzzaDB (GPU or CPU) | Executes a childless whole-query native plan on the selected GPU or CPU backend. |
| `duckdb` | DuckDB 1.3.0 | Runs the untouched DuckDB CPU plan (also used as the independent SQL correctness oracle). |

---

## Multi-Workload Verification & Performance

TenzzaDB is verified across arbitrary schemas, 3-level randomized differential & TLP fuzzing, TPC-H, full-scale 100M-row ClickBench, and unseen LLM-generated `ClickBench/random/` queries with **zero** custom `TQEX_*` tuning environment variables (`"tuned": "no"`):

| Workload / Suite | Scope & Oracle Verification | Measured Results / Status |
|---|---|---|
| **Ad-Hoc DuckDB / Parquet / Vortex SQL** | Arbitrary user schemas via `tenzza sql` / `tqex sql --show-status` + `tqex_storage_stats()` (`test/test_sql_cli.py`, `test/test_parquet_direct_storage.py`, `test/test_vortex_direct_storage.py`) | Exact match vs DuckDB 1.3.0; verifies `fused` (`COL_FIXED_COMP` / `COL_VARCHAR_NATIVE_COMP`, `rg_scan_fallback_count == 0`), `physical_variant`, `storage_backend` (`duckdb`/`parquet`/`vortex`), `io_transport`, and writable uncheckpointed fail-closed safety |
| **3-Level SQL Generator & Minimizer** | Level-1 Forced-Variant Matrix (7 DuckDB encodings + Parquet + real `VTXF` Vortex + corners), Level-2 Subplan Pushdown Equivalence, Level-3 Differential + Scoped SQLancer TLP + State/Concurrency Invariance, Zeller `ddmin` Minimizer (`test/test_sql_generator_smoke.py`, `test/test_random_sql_fuzz.py`) | Zero oracle mismatches across CPU CI and GPU runs |
| **TPC-H SF1 (22 / 22 Queries)** | Full 22-query canonical suite (`test_workloads/tpch/verify_tpch.py`) | **22/22 PASS** on GPU (`--require-native`) and `tqex-hybrid` (0 oracle mismatches, 0 fallbacks, 0 children); SF0.01 CPU CI **22/22 PASS** |
| **ClickBench 100M Official Protocol (43 / 43 Queries, `2026-12-06`)** | Official 99,997,497-row `hits` table via real `benchmarks/clickbench/` HTTP/TSV lifecycle (per-query restart), default `mode="auto"`, `"tuned": "no"` (zero `TQEX_*` tuning), validated by upstream `ClickBench/validate-results.py` ([RTX 4090 JSON](benchmarks/clickbench/results/20261206/local-rtx4090-24gb.json), [SOTA report](docs/benchmarks/2026-12-06-clickbench-100m-gpu-sota-hot-run.md)) | **Local NVIDIA RTX 4090 24 GB (`sm_89`, CUDA 13.1, Warm OS page cache / `drop_caches=false`)**: Cold **`8.1018 s`** (`125.88 ms` geomean — **12.08× faster** than Run 1 `97.884 s`, beating same-machine 32-core ClickHouse Cold `9.073 s`), Hot **`0.1966 s`** (`4.24 ms` geomean — **34.5×** faster hot than 32-core ClickHouse `6.780 s`, **2.64×** faster than ClickBench All-Track #1 `intent-gizmosql` `0.519 s`, **5.47×** faster than SiriusDB GH200 `1.076 s`), **43/43 live DuckDB 1.3.0 Oracle PASS**, **43/43 `FAST_ONLY`**, 0 fallbacks / 0 children / 0 cache / 0 seg fallbacks (`24.64 GB` DB). **Persistent-mode 43Q (24 GB VRAM)**: Cold **`2.3225 s`**, Hot **`0.2499 s`** (`4.96 ms` geomean), peak `17.2 GB` VRAM, 14 clean LRU evictions, **0 OOM**. **Cloud AMD Instinct MI300X 192 GB HBM3 (`gfx942`, ROCm 7.2.4, 43/43 live Oracle PASS, 43/43 `FAST_ONLY`)**: Warm OS page cache (`drop_caches=false`) Cold **`6.058 s`** / Hot **`0.280 s`**; **Genuine Cold Disk** (`drop_caches=true` before EVERY query) Cold **`18.670 s`** / Hot **`0.283 s`**. |
| **Upstream `ClickBench/random/` (`20261112`, 100M Rows) vs ClickHouse (`2026-12-06`)** | 30 unseen LLM SQL queries × 3 repeats × 4 concurrent workers = 90 executions ([validated report](benchmarks/clickbench/results/20261206/random-vs-clickhouse-local-rtx4090.json), `--validate-report` OK) | **TenzzaDB (`31.054 s`, `90/90 ok`, 0 restarts/crashes/timeouts)** beats **same-machine 32-core `ClickHouse 26.12.1.1868` (`49.379 s`)** by **`1.59×` wall time** and **`2.37×` shifted geomean** (`standard_gap = 0.2408`, **`random_gap = 0.4213`**, winning **23/30 queries**, up to **20.6×** on `q022`), **`widening = 1.75× <= 2.0×` -> `level = "production"` (`production_passes = true`)** |

> **Cold-Run Benchmark Methodology Note (`drop_caches=false` vs `drop_caches=true`)**: Unprivileged WSL2 and container environments cannot write `/proc/sys/vm/drop_caches` (`drop_caches=false`), so cold-run timings (`r[0]`) on WSL2 RTX 4090 (`8.1018 s` restart / `2.3225 s` persistent) and MI300X Warm OS page cache (`6.058 s`) measure cold process + cold GPU VRAM load with warm OS page cache, whereas privileged native Linux hosts (`drop_caches=true`, e.g., MI300X `sync && echo 3 > /proc/sys/vm/drop_caches` before **every** query: `18.670 s`) flush OS page caches to measure end-to-end NVMe-to-HBM3 cold runs. Every committed benchmark report records `drop_caches` status explicitly.

See [Benchmark Methodology & Multi-Workload Verification](docs/benchmarks.md) and [benchmarks/clickbench/README.md](benchmarks/clickbench/README.md) for full reproduction commands, Colab A100 baseline history, and oracle validation.

---

## Project Layout

```text
TQEX/                         # TenzzaDB repository
├── Makefile                  # One-command setup, build, build-server, lint, test, bench-clickbench, clean
├── tqex/                     # Public Python SQL API (`tqex.connect`, `storage_stats`) and `tenzza` / `tqex` CLIs
├── duckdb_extension/         # DuckDB 1.3.0 optimizer hook & 73-col status (`tqex_hook_status.cpp`)
│   └── src/
│       ├── planner/          # Unified Fragment IR, FragmentPushdown, ExprProgramLowerer, modular native_plan_*.cpp
│       ├── runtime/          # KernelRegistry, PhysicalGpuFragment, macro-table c_abi_bridge, modular exec_*.cpp (0 .inc)
│       └── storage/          # CompressedStorageSource, AsyncIoTransport, DuckDB / Parquet / Vortex (`read_vortex`) adapters
├── native/                   # C++20 / CUDA / AMD ROCm HIP operators, C ABI, AOT TileLang, Zero-GIL C++ server
│   ├── include/              # 9 documented pure-C ABI headers (zero LibTorch/DuckDB exposure)
│   ├── runtime/              # gpu_codec.hip, ScratchArenaPool, duckdb_semantics.hpp, device-only tcr_prim_compat.hpp
│   ├── tcr/                  # Zero-LibTorch 10 CUB/rocPRIM primitives + TcrWindow / TcrSetOps
│   ├── string_engine/        # 5-layer GPU String Engine (S1..S5)
│   ├── expr_engine/          # 4-variant GPU Expr Engine (E1..E4)
│   ├── kernels/              # Multi-variant GroupBy (A0..A8), Complex Join (J1..J6), multi-key GPU Sort
│   ├── server/               # Zero-GIL multi-threaded C++ HTTP/TSV server (`tenzza_http_server.cpp`)
│   ├── src/                  # PinnedRingPool, compressed GPU column store, AOT TileLang artifacts, frozen CPU ATen ops
│   └── tilelang/             # 28 TileLang PrimFuncs, dual-backend AOT generator & kernel tests
├── verification/             # 3-Level SQL Generator, Zeller ddmin Minimizer, Level-1 Oracle Matrix & regressions/
├── scripts/
│   ├── ci/                   # Recursive anti-hack, ROCm portability, and TileLang codegen sync guards
│   └── evolve/               # Trusted-base hotspot profiler & 4-gate verifier (`profile_workload.py`, `verify_candidate.py`)
├── .agents/skills/           # SkySynth 5-Role autonomous kernel evolution skill (`tenzza-evolve/SKILL.md`)
├── benchmarks/clickbench/    # Drop-in ClickHouse/ClickBench suite, tie-aware oracle & random harness
├── notebooks/                # Google Colab GPU quickstart notebook
├── test/                     # Contract, CLI, CI guard, thread-cap, storage, concurrency, evolve & fuzz tests
├── test_workloads/clickbench/# ClickBench SQL/C ABI integration & unit test suites
├── test_workloads/tpch/      # Canonical TPC-H dbgen, 22 SQL queries, oracle & fast-only GPU tests
├── docs/                     # Architecture, support matrix, kernel guide, SQL, benchmarks, roadmap
├── legacy/                   # Archived pre-native Python engine prototype (not imported by active code)
└── third_party/              # Pinned DuckDB v1.3.0 & extension-ci-tools checkouts
```

---

## Development & Verification

```bash
# Run recursive anti-hack, AMD ROCm portability, and TileLang codegen sync guards
make lint REQUIRE_CODEGEN=1

# Run C++23 forward-compatibility canary build (0 warnings)
make -C native canary-cxx23

# Run native C ABI tests and core Python verification suites
make test

# Verify SkySynth tenzza-evolve guardrails & lockstep documentation
.venv/bin/pytest -rs test/test_evolve_guardrails.py test/test_documentation.py

# Run bounded ClickBench suite smoke (or pass DB=<path.duckdb> for full verification)
make bench-clickbench
```

Want to add a new GPU kernel or evolve one autonomously? Follow the step-by-step guide in [docs/extending-kernels.md](docs/extending-kernels.md) (including `.agents/skills/tenzza-evolve/SKILL.md`) and read [CONTRIBUTING.md](CONTRIBUTING.md).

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
