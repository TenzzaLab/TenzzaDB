# Repository Guidelines

Repository engineering guidelines for **TenzzaDB *(formerly TQEX)***. *(Internal package, extension, C ABI, and file prefixes retain `tqex` for compatibility.)*

## Project Layout

- `Makefile`: top-level workflow targets (`setup`, `build`, `lint`, `test`, `bench-clickbench`, `clean`).
- `tqex/`: public Python SQL driver (`tqex.connect`), Linux `RTLD_GLOBAL` symbol bridge, and `tenzza` / `tqex` console CLI (`tenzza sql` / `tqex sql` / `python -m tqex sql`).
- `duckdb_extension/`: DuckDB 1.3.0 optimizer hook (`tqex_optimizer_hook.cpp`), unified Fragment IR & bottom-up pushdown (`src/planner/fragment_ir.{hpp,cpp}`, `src/planner/fragment_pushdown.{hpp,cpp}`), physical GPU fragment operators (`src/runtime/physical_gpu_fragment.{hpp,cpp}`), AST-driven native lowerer (`src/planner/native_plan_*.cpp`, `native_stage_graph.cpp`), childless physical execution root (`physical_tqex_execution.cpp`), legacy `--mode auto` leaf pushdown (`logical_tqex_subtree.cpp`), and modular runtime/storage adapters (`src/runtime/`, `src/storage/`).
- `native/`: C++20 / CUDA / AMD ROCm HIP operators and C ABI:
  - `native/include/`: device-neutral C ABI headers (zero LibTorch or DuckDB C++ objects).
  - `native/src/`: resident GPU column store & portable HIP/CUDA operators (`tqex_gpu_*.hip`, `tqex_rocm_*.hip`, `tqex_tcr_*`), AOT-generated TileLang kernels (`tqex_tl_tcr_generated*`), and composable C++20 TCR/ATen operators.
  - `native/tilelang/`: TileLang PrimFuncs (`tcr_fused_ops.py`), dual-backend AOT generator (`generate_kernels.py`), and kernel unit tests (`test_tcr_fused_ops.py`).
- `benchmarks/clickbench/`: drop-in `ClickHouse/ClickBench`-compatible suite (`benchmark.sh`, `server.py`, `start`/`stop`/`load`/`query`), 3-stage tie-aware SQL oracle (`verify_oracle.py`), and `ClickBench/random/` vs ClickHouse widening harness (`run_random_vs_clickhouse.py`).
- `scripts/ci/`: static purity and portability guards (`check_anti_hack.py`, `check_rocm_portability.py`, `check_tilelang_codegen.py`).
- `notebooks/`: Google Colab GPU quickstart notebook (`tqex_gpu_quickstart.ipynb`).
- `test/`: contract, CLI, CI guard, thread-cap, native library smoke, ClickBench suite, and random SQL differential fuzz tests.
- `test_workloads/clickbench/`: ClickBench integration, SQL, and native C ABI test suites.
- `test_workloads/tpch/`: canonical TPC-H data generator, 22 SQL queries, oracle verifier, and stage-graph tests.
- `docs/`: architecture, operator support matrix (`docs/operator-support-matrix.md`), extending-kernels guide (`docs/extending-kernels.md`), SQL interface, benchmarks (`docs/benchmarks/archive/` for legacy dumps), roadmap, and troubleshooting.
- `legacy/`: retired pre-native Python prototype (`src/`, `config.py`, and retired workload/bridge scripts); zero active code or tests import from `legacy/`.

## Setup, Build, and Run

Use Linux, Python 3.11+, and pinned `requirements.txt` (`duckdb==1.3.0`, `torch==2.11.0`):

```bash
make setup            # or `make setup CPU=1` on CPU-only hosts
make build            # auto-detects local GPU SM arch; override with CUDA_ARCH_LIST=...
make lint             # anti-hack, ROCm portability, TileLang codegen sync
make test             # native C ABI tests + core Python suites
```

Exercise the public interface with `.venv/bin/tenzza sql` / `.venv/bin/tqex sql` (or `.venv/bin/python -m tqex sql`); never add production hand-written query pipelines.

## Architecture, Purity, and Coding Rules

- Keep standard SQL as the only public query language and preserve whole-query engine ownership (`auto`, `tqex-gpu`, `tqex-hybrid`, `duckdb`). Whole-query native plans (`WHOLE_QUERY_ROOT` via `PhysicalTqexExecution` or childless `PhysicalGpuFragmentSource`) must remain strictly childless (`native_physical_children == 0`) and never splice DuckDB physical operators underneath a whole-query root. Under `--mode auto` when `!require_native`, unified bottom-up `FragmentPushdown` over `Fragment IR` may push childless leaf sources (`LEAF_SOURCE` via `PhysicalGpuFragmentSource`, superseding `PhysicalTqexSubtree`) and non-leaf streaming GPU operators (`STREAMING_OPERATOR` via `PhysicalGpuFragmentOperator`, ingesting DuckDB `DataChunk` children with exact `native_physical_children` accounting). Unsupported `--require-native` plans must fail closed with a stable `TqexSupportCode`.
- **Anti-hack purity (`scripts/ci/check_anti_hack.py`)**: Never introduce benchmark names (`ClickBench`), wave campaign labels (`res_wave`, `Wave 1..9`), query IDs (`Q01..Q43`, `Q6_SCAN`), or hardcoded benchmark table/column/literal checks (`"lineitem"`, `"part"`, `SearchEngineID`, `UserID`, `Referer`, `Brand#12`, etc.) into production trees (`native/include/`, `native/src/`, `native/tilelang/tcr_fused_ops.py`, `duckdb_extension/src/`, `tqex/`). AMD hardware wavefront terms (`wave32`, `wave64`, `warpSize`) are permitted.
- **AMD ROCm portability (`scripts/ci/check_rocm_portability.py`)**: All GPU `.hip` files and GPU headers must use `hip*` APIs via `native/src/tqex_gpu_compat.hpp`, avoid raw `cuda*` APIs, avoid CUDA-only warp-sync intrinsics (`__shfl*_sync`, `__ballot_sync`, `__syncwarp`) and hardcoded `0xffffffffu` 32-bit warp masks, and avoid device spin-wait locks.
- **TileLang codegen sync (`scripts/ci/check_tilelang_codegen.py`)**: Whenever `native/tilelang/tcr_fused_ops.py` changes, regenerate `native/src/tqex_tl_tcr_generated_{cuda.cu,hip.hip}` and `tqex_tl_tcr_generated.hpp` via `.venv/bin/python native/tilelang/generate_kernels.py` and verify with `--verify-codegen`.
- Follow [docs/extending-kernels.md](docs/extending-kernels.md) when adding a fused GPU kernel, instrument `RecordExecutionPath("fused", "<operator_family>")`, and update [docs/operator-support-matrix.md](docs/operator-support-matrix.md).
- Compile the production native backend as C++20, keep `make -C native canary-cxx23` warning-clean, keep C ABI declarations in `native/include/` free of LibTorch/DuckDB C++ types, and keep every direct `duckdb.connect()` within `threads <= 8` (`test/test_cpu_thread_contract.py`).

## Verification

Run the smallest relevant test first, then the repository gates:

```bash
make lint
make -C native canary-cxx23
make test
.venv/bin/python native/tilelang/test_tcr_fused_ops.py
TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:0 .venv/bin/python -m pytest -q test/test_sql_cli.py test/test_random_sql_fuzz.py
```

## Changes and Data Safety

Keep diffs focused and update documentation in sync (`pytest -q test/test_documentation.py`). Use intent-first commit subjects with Lore trailers (`Tested:`, `Scope-risk:`). Never commit `.venv/`, `native/build*`, `duckdb_extension/build/`, `website/`, generated CSV/Parquet/DuckDB datasets, `.duckdb-tmp/`, or tracked `.pyc` files.
