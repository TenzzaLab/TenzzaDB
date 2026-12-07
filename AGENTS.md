# Repository Guidelines

Repository engineering guidelines for **TenzzaDB *(formerly TQEX)***. *(Internal package, extension, C ABI, and file prefixes retain `tqex` for compatibility.)*

## Project Layout

- `Makefile`: top-level workflow targets (`setup`, `build`, `build-server`, `lint`, `test`, `bench-clickbench`, `clean`).
- `tqex/`: public Python SQL driver (`tqex.connect`, `status()`, `storage_stats()`), Linux `RTLD_GLOBAL` symbol bridge, and `tenzza` / `tqex` console CLI (`tenzza sql` / `tqex sql` / `python -m tqex sql` with `--show-status` merging storage telemetry).
- `duckdb_extension/`: DuckDB 1.3.0 optimizer hook (`tqex_optimizer_hook.cpp`) and 73-column status table function (`tqex_hook_status.cpp`, additive col 73 `physical_variant`), organized into modular `-std=c++11` TUs (`<= 2,500` LOC cap, **0 `.inc` files**):
  - `src/planner/`: unified `Fragment IR` (`fragment_ir.{hpp,cpp}`), bottom-up `FragmentPushdown` (`fragment_pushdown.{hpp,cpp}`), `ExprProgramLowerer` (`expr_program_lowerer.{hpp,cpp}`), and modular `native_plan_*.cpp`.
  - `src/runtime/`: declarative 1:M `KernelRegistry` & `KernelSelector` (`10` bounded `LogicalOpClass`es), `PhysicalGpuFragment{Source,Operator}`, macro-table `c_abi_bridge_*.cpp`, modular `exec_*.cpp`, and retired `legacy_scans/*.cpp`.
  - `src/storage/`: pluggable `CompressedStorageSource` (`DuckDBSegmentAdapter`, `ParquetDirectAdapter`, `VortexDirectAdapter` + `read_vortex`), `AsyncIoTransport` (`gds`/`io_uring`/`pread`), and `StorageSourceFactory`; race-free 9-col `tqex_storage_stats()` (`src/tqex/execution/duckdb_storage_stats.{hpp,cpp}`).
- `native/`: C++20 / CUDA / AMD ROCm HIP zero-LibTorch **Three-Tier Execution Architecture** (`libtqex_rocm_fast.so`, with legacy ATen `libtqex_libtorch.so` frozen for CPU-only CI) + zero-GIL C++ HTTP server:
  - `native/include/`: 9 documented pure-C ABI headers (zero CUDA/HIP/CUB/rocPRIM/LibTorch/DuckDB C++ types).
  - `native/runtime/`: `gpu_codec.hip` (`SNAPPY`/`LZ4_RAW`/optional `libnvcomp.so`), multi-stream `ScratchArenaPool` (`scratch_arena_pool.{hpp,hip}`), device-only `duckdb_semantics.hpp`, device-TU-only `tcr_prim_compat.hpp`, and `rocm_async_contains.hpp`.
  - `native/tcr/`, `native/string_engine/`, `native/expr_engine/`, `native/kernels/`: 10 native CUB/rocPRIM TCR primitives + `TcrWindow`/`TcrSetOps`, 5-layer `String Engine` (`S1..S5`), 4-variant `Expr Engine` (`E1..E4`), 9-variant `GroupBy` (`A0..A8`), 6-variant `Complex Join` (`J1..J6` + `join_key_codec.hpp`), and unbounded multi-key GPU `Sort` (linked exclusively into `_tqex_fast_only_gpu_sources`).
  - `native/server/`: zero-GIL multi-threaded C++ HTTP/1.1 TSV server (`tenzza_http_server.cpp`, built via `make build-server`).
  - `native/src/`: `PinnedRingPool`, compressed adaptive GPU column store, AOT TileLang artifacts (`tqex_tl_tcr_generated*`), and frozen CPU-only ATen operators.
  - `native/tilelang/`: 28 TileLang PrimFuncs (`tcr_fused_ops.py`), dual-backend AOT generator (`generate_kernels.py`), and kernel unit tests (`test_tcr_fused_ops.py`).
- `verification/`: 3-Level SQL Generator (`sql_generator/{plan_fuzzer,subplan_equiv,minimizer}.py`), Level-1 Forced-Variant Oracle Matrix (`variant_oracle_matrix/harness.py`), and additive-only co-evolving `variant_oracle_matrix/regressions/`.
- `scripts/ci/` & `scripts/evolve/` & `.agents/skills/tenzza-evolve/`: recursive static purity/portability/codegen guards (`check_anti_hack.py`, `check_rocm_portability.py`, `check_tilelang_codegen.py`), plus the **SkySynth 5-Role `tenzza-evolve` skill** and trusted-base `profile_workload.py` / `verify_candidate.py`.
- `benchmarks/clickbench/`: drop-in `ClickHouse/ClickBench`-compatible suite (`benchmark.sh`, `server.py`, `start`/`stop`/`load`/`query`), 3-stage tie-aware SQL oracle (`verify_oracle.py`), and `ClickBench/random/` vs ClickHouse widening harness (`run_random_vs_clickhouse.py`).
- `notebooks/`: Google Colab GPU quickstart notebook (`tqex_gpu_quickstart.ipynb`).
- `test/`: contract, CLI, CI guard, thread-cap, storage, concurrency pool, kernel registry, SQL generator, evolve guardrails, native library smoke, ClickBench suite, and random SQL differential fuzz tests.
- `test_workloads/clickbench/`: ClickBench integration, SQL, and native C ABI test suites.
- `test_workloads/tpch/`: canonical TPC-H data generator, 22 SQL queries, oracle verifier, and zero-LibTorch GPU tests.
- `docs/`: architecture, operator support matrix (`docs/operator-support-matrix.md`), extending-kernels guide (`docs/extending-kernels.md`), SQL interface, benchmarks (`docs/benchmarks/archive/` for legacy dumps), roadmap, and troubleshooting.
- `legacy/`: retired pre-native Python prototype (`src/`, `config.py`, and retired workload/bridge scripts); zero active code or tests import from `legacy/`.

## Setup, Build, and Run

Use Linux, Python 3.11+, and pinned `requirements.txt` (`duckdb==1.3.0`, `torch==2.11.0`):

```bash
make setup            # or `make setup CPU=1` on CPU-only hosts
make build            # auto-detects local GPU SM arch; builds native/, duckdb_extension/, and tenzza_http_server
make lint             # recursive anti-hack, ROCm portability, TileLang codegen sync
make test             # native C ABI tests + core Python suites
```

Exercise the public interface with `.venv/bin/tenzza sql` / `.venv/bin/tqex sql` (or `.venv/bin/python -m tqex sql`); never add production hand-written query pipelines.

## Architecture, Purity, and Coding Rules

- Keep standard SQL as the only public query language and preserve whole-query engine ownership (`auto`, `tqex-gpu`, `tqex-hybrid`, `duckdb`). Whole-query native plans (`WHOLE_QUERY_ROOT` via `PhysicalTqexExecution` or childless `PhysicalGpuFragmentSource`) must remain strictly childless (`native_physical_children == 0`) and never splice DuckDB physical operators underneath a whole-query root. Under `--mode auto` when `!require_native`, unified bottom-up `FragmentPushdown` over `Fragment IR` may push childless leaf sources (`LEAF_SOURCE` via `PhysicalGpuFragmentSource`, superseding `PhysicalTqexSubtree`) and non-leaf streaming GPU operators (`STREAMING_OPERATOR` via `PhysicalGpuFragmentOperator`, ingesting DuckDB `DataChunk` children with exact `native_physical_children` accounting). Unsupported `--require-native` plans must fail closed with a stable `TqexSupportCode`.
- **Anti-hack purity (`scripts/ci/check_anti_hack.py`)**: Never introduce benchmark names (`ClickBench`), wave campaign labels (`res_wave`, `Wave 1..9`), query IDs (`Q01..Q43`, `Q6_SCAN`), or hardcoded benchmark table/column/literal checks (`"lineitem"`, `"part"`, `SearchEngineID`, `UserID`, `Referer`, `Brand#12`, etc.) into production trees (`native/{include,runtime,tcr,string_engine,expr_engine,kernels,server,src}/`, `native/tilelang/*.py` excl. `test_*.py`, `duckdb_extension/src/`, `tqex/`, or `scripts/evolve/`). AMD hardware wavefront terms (`wave32`, `wave64`, `warpSize`) are permitted.
- **AMD ROCm portability (`scripts/ci/check_rocm_portability.py`)**: All GPU `.hip` files and GPU headers (`.hpp`/`.cuh`) must use `hip*` APIs via `native/src/tqex_gpu_compat.hpp`, avoid raw `cuda*` APIs, avoid CUDA-only warp-sync intrinsics (`__shfl*_sync`, `__ballot_sync`, `__syncwarp`) and hardcoded `0xffffffffu` 32-bit warp masks, and avoid device spin-wait locks. Keep `native/runtime/tcr_prim_compat.hpp` device-TU-only (never included from host `.cpp`).
- **TileLang codegen sync (`scripts/ci/check_tilelang_codegen.py`)**: Whenever `native/tilelang/tcr_fused_ops.py` changes, regenerate `native/src/tqex_tl_tcr_generated_{cuda.cu,hip.hip}` and `tqex_tl_tcr_generated.hpp` via `.venv/bin/python native/tilelang/generate_kernels.py` and verify with `--verify-codegen`.
- **Autonomous evolution trust boundary (`.agents/skills/tenzza-evolve/SKILL.md`)**: Always execute `scripts/evolve/verify_candidate.py` from the trusted `--base-repo` checkout (never from a candidate worktree), never edit protected paths (`scripts/ci/*`, `scripts/evolve/*`, `third_party/duckdb/*`, or existing tests), place Red-Team counterexamples strictly as additive files under `verification/variant_oracle_matrix/regressions/`, keep `max_generations <= 3`, and never auto-merge or `git push`.
- Follow [docs/extending-kernels.md](docs/extending-kernels.md) when adding a GPU kernel or `PhysicalKernelDescriptor` variant, instrument `RecordExecutionPath("fused", "<operator_family>")`, and update [docs/operator-support-matrix.md](docs/operator-support-matrix.md) and `test/test_documentation.py` in lockstep.
- Compile `duckdb_extension/src/` as strict `-std=c++11` (zero patches to `third_party/duckdb`, 0 `.inc` files, `<= 2,500` LOC cap per file), compile `native/` as C++20, keep `make -C native canary-cxx23` warning-clean, keep C ABI declarations in `native/include/` pure C, and keep every direct `duckdb.connect()` within `threads <= 8` (`test/test_cpu_thread_contract.py`).

## Verification

Run the smallest relevant test first, then the repository gates:

```bash
make lint REQUIRE_CODEGEN=1
make -C native canary-cxx23
make test
.venv/bin/python native/tilelang/test_tcr_fused_ops.py
.venv/bin/pytest -rs test/test_documentation.py test/test_evolve_guardrails.py test/test_kernel_registry.py test/test_sql_generator_smoke.py
TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:0 .venv/bin/python -m pytest -q test/test_sql_cli.py test/test_random_sql_fuzz.py
```

## Changes and Data Safety

Keep diffs focused and update documentation in sync (`pytest -q test/test_documentation.py`). Use intent-first commit subjects with Lore trailers (`Tested:`, `Scope-risk:`). Never commit `.venv/`, `native/build*`, `native/server/build/`, `duckdb_extension/build/`, `website/`, generated CSV/Parquet/DuckDB datasets, `.duckdb-tmp/`, or tracked `.pyc` files.
