# Contributing

Thanks for contributing to **TenzzaDB *(formerly TQEX)***. By submitting a contribution, you agree that it is licensed under the [Apache License 2.0](LICENSE). *(Internal package, extension, C ABI, and file prefixes retain `tqex` for compatibility.)*

---

## Core Design Boundaries

TenzzaDB accepts arbitrary standard SQL and preserves clear engine ownership boundaries:

- **SQL is the only public input**: Never add production hand-written query pipelines or query-ID / schema-name specialization.
- **Childless native execution**: Whole-query native plans run inside one childless `PhysicalTqexExecution` (`native_physical_children == 0`); never splice DuckDB physical operators underneath `PhysicalTqexExecution`. Leaf GPU subtree pushdown (`LogicalTqexSubtree` / childless `PhysicalTqexSubtree`) is strictly scoped to `--mode auto` (`!require_native`) with fail-safe CPU fallback.
- **Fail-closed `--require-native`**: Unsupported plans under `--require-native` must fail with a stable `TqexSupportCode` (`NATIVE_PLAN_UNAVAILABLE`, `UNSUPPORTED_EXPRESSION`, etc.) instead of silently falling back to DuckDB.
- **Oracle-verified Two-Tier Kernel Fusion**: Coarse-grained fused GPU kernels (`kernel_tier = "fused"`) and composable TCR pipelines (`kernel_tier = "tcr_pipeline"`) must match DuckDB 1.3.0 row-for-row across NULLs, empty strings, duplicates, overflow boundaries, and ties.
- **Clean C ABI & Dual-Backend Portability**: Keep public ABI declarations in `native/include/` free of LibTorch/DuckDB C++ objects, keep GPU `.hip` files portable across NVIDIA CUDA and AMD ROCm HIP via `native/src/tqex_gpu_compat.hpp`, and keep TileLang generated files byte-exact with `native/tilelang/tcr_fused_ops.py`.

---

## Repository Component Map

| Area | Path | Responsibility |
|---|---|---|
| Build & workflow | `Makefile`, `pyproject.toml` | One-command `setup`, `build`, `lint`, `test`, `bench-clickbench`, `clean`, and `tenzza` / `tqex` CLI entrypoints |
| Public SQL API & CLI | `tqex/connection.py`, `tqex/cli.py` | Connection configuration, Linux `RTLD_GLOBAL` symbol bridge, CLI formatting & error hints |
| DuckDB integration | `duckdb_extension/src/tqex_optimizer_hook.cpp` | Whole-query engine selection, prepare/execute hooks, 72-column `tqex_hook_status()` (`kernel_tier`, `operator_family`) |
| Native AST lowering | `duckdb_extension/src/tqex/native_plan.cpp`, `native_stage_graph.cpp` | General topology/type/encoding lowering and typed stage-graph validation |
| Physical execution | `duckdb_extension/src/tqex/physical_tqex_execution.cpp`, `logical_tqex_subtree.cpp`, `execution/*.inc` | Childless execution root, `--mode auto` GPU leaf subtree pushdown, Kernel Selection Optimizer, GPU column-store loader, fused fast paths |
| Native GPU & TCR kernels | `native/include/`, `native/src/`, `native/tilelang/` | Resident GPU column store, portable CUDA/ROCm kernels (`*.hip`), AOT TileLang PrimFuncs, C++20 TCR/ATen operators |
| ClickBench official suite | `benchmarks/clickbench/` | Drop-in `ClickHouse/ClickBench` suite, 3-stage tie-aware SQL oracle (`verify_oracle.py`), `ClickBench/random/` harness |
| CI purity & sync guards | `scripts/ci/` | `check_anti_hack.py`, `check_rocm_portability.py`, `check_tilelang_codegen.py` |
| Core tests | `test/` | Documentation, CPU thread cap, CLI, CI guards, native library smoke, ClickBench suite, random SQL differential fuzzer |
| Workload test suites | `test_workloads/clickbench/`, `test_workloads/tpch/` | ClickBench SQL/C ABI suites and canonical TPC-H dbgen, 22 SQL queries, oracle & stage-graph tests |
| Archived legacy engine | `legacy/` | Retired pre-native Python prototype (zero active imports; see [legacy/README.md](legacy/README.md)) |

Start with [docs/README.md](docs/README.md), [docs/architecture.md](docs/architecture.md), [docs/operator-support-matrix.md](docs/operator-support-matrix.md), and [docs/extending-kernels.md](docs/extending-kernels.md).

---

## Setup & Build

Use Linux, Python 3.11+, a C++20 compiler, and CUDA or AMD ROCm for GPU builds:

```bash
# Idempotently create .venv, install deps + editable `tenzza` / `tqex` CLIs, and clone pinned DuckDB v1.3.0
make setup
# (For CPU-only hosts: `make setup CPU=1`)

# Build native library (auto-detects local GPU SM arch) and DuckDB extension
make build

# Run C++23 forward-compatibility canary (must remain warning-clean)
make -C native canary-cxx23
```

To target a specific CUDA SM architecture, pass `CUDA_ARCH_LIST=8.0` (or `"8.0;8.9;9.0"`) to `make build` / `make -C native`.

---

## Adding a Fused GPU Kernel or Native Operator

Follow the step-by-step workflow in **[docs/extending-kernels.md](docs/extending-kernels.md)**:

1. Author a TileLang PrimFunc in `native/tilelang/tcr_fused_ops.py` or a portable HIP operator in `native/src/` using `native/src/tqex_gpu_compat.hpp`.
2. If touching TileLang, regenerate dual-backend CUDA (`.cu`), AMD ROCm HIP (`.hip`), and header (`.hpp`) via `.venv/bin/python native/tilelang/generate_kernels.py`.
3. Register general topology/type/encoding matching in `duckdb_extension/src/tqex/` with **zero** table/column/query-ID/literal hardcoding, instrument `RecordExecutionPath("fused", "<operator_family>")`, and document the operator in [docs/operator-support-matrix.md](docs/operator-support-matrix.md).
4. Add C ABI tests (`native/tilelang/test_tcr_fused_ops.py` or `test_workloads/clickbench/test_libtorch_*_c_api.py`) and end-to-end SQL oracle tests (`test/test_sql_cli.py`, `test/test_random_sql_fuzz.py`).

---

## Mandatory Lint & Verification Gates

Run all three CI guards locally via `make lint`:

- **`scripts/ci/check_anti_hack.py`**: Enforces zero benchmark-specific identifiers (`ClickBench`, `res_wave`, `Wave 1..9`, `Q01..Q43`, `Q6_SCAN`, hardcoded `"lineitem"`/`"part"`/`SearchEngineID`/`Referer`/`UserID`/`Brand#12`/etc.) across production source trees. AMD ROCm wavefront terms (`wave32`, `wave64`, `warpSize`) are allowed; there are zero allowlist bypasses.
- **`scripts/ci/check_rocm_portability.py`**: Enforces zero unguarded `cuda*` runtime APIs, CUDA warp-sync intrinsics (`__shfl*_sync`, `__ballot_sync`, `__syncwarp`), direct `<cuda_runtime.h>` includes, or hardcoded `0xffffffffu` warp-32 masks in `.hip` and GPU header files.
- **`scripts/ci/check_tilelang_codegen.py`**: Validates 1-to-1 structural sync across `tcr_fused_ops.py` and the generated `.hpp`/`.cu`/`.hip` files in CPU CI mode, and asserts byte-exact live TileLang lowering under `--verify-codegen` (`make lint REQUIRE_CODEGEN=1`).

Run the test suites:

```bash
# Static purity, ROCm portability, and TileLang codegen sync
make lint

# Native C ABI tests + core Python contracts, CLI, fuzz, ClickBench suite, and TPC-H harness
make test

# Direct TileLang + resident GPU column-store unit tests (requires GPU)
.venv/bin/python native/tilelang/test_tcr_fused_ops.py

# GPU Differential Fuzzer and CLI observability checks (requires GPU)
TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:0 .venv/bin/python -m pytest -q \
  test/test_sql_cli.py \
  test/test_random_sql_fuzz.py

# Focused DuckDB execution mode & whole-query tests
.venv/bin/python -m pytest -q \
  test_workloads/clickbench/test_duckdb_execution_modes.py \
  test_workloads/clickbench/test_duckdb_whole_query_execution.py \
  test_workloads/tpch/test_prepare_tpch.py \
  test_workloads/tpch/test_tpch_harness.py
```

---

## Benchmark & Evidence Rules

- Always verify correctness against DuckDB 1.3.0 (`benchmarks/clickbench/verify_oracle.py` or `test_workloads/tpch/verify_tpch.py`) before recording timings.
- Always report hardware/VRAM, OS, dataset row count, cold/hot protocol, `drop_caches` status, `kernel_tier`, `operator_family`, `native_physical_children`, and `cpu_fallback_executions`.
- Keep all local verification/DuckDB connections within the 8-core CPU thread cap enforced by `test/test_cpu_thread_contract.py`.
- Official ClickBench timings must run with zero custom `TQEX_*` tuning environment variables (`"tuned": "no"`) and include full row serialization.

---

## Data Safety & Commit Style

Never commit `.venv/`, `native/build*`, `duckdb_extension/build/`, `website/`, generated CSV/Parquet/DuckDB datasets, `.duckdb-tmp/`, profiler captures, or `.pyc` files.

Use intent-first commit subjects with descriptive Lore trailers:

```text
docs(kernels): document new resident grouped-agg operator in support matrix

Tested: make lint && .venv/bin/python -m pytest -rs test/test_documentation.py
Scope-risk: narrow
```
