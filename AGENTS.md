# Repository Guidelines

Repository engineering guidelines for **TenzzaDB** (v2 Clean-Cut Architecture).

## Project Layout

- `Makefile`: top-level workflow targets (`setup`, `build`, `build-release-fatbin`, `build-server`, `verify-packaging`, `lint`, 4-tier pyramid `verify-quick` / `verify-full` / `verify-nightly` / `verify-weekly`, `bench-clickbench`, `clean`).
- `engine/`: pure-native C++20 / NVIDIA CUDA / AMD ROCm HIP compute engine (`libtenzza_engine.so`; zero third-party tensor runtime dependencies, zero runtime Python/TVM) + minimal HTTP server:
  - `engine/include/`: exactly **12** pure-C11 ABI headers (`tenzza_*.h`, zero vendor CUDA/HIP/CUB/rocPRIM/DuckDB C++ types; `TenzzaStream = void*`; `tenzza_storage_api.h` has 0 operator slots; 3 relocated resident fixed-agg fast paths in `tenzza_agg_api.h`; Apple Silicon `TENZZA_BACKEND_METAL` & `unified_memory` reserved).
  - `engine/runtime/`: `device_probe.hip`, `gpu_compat.hpp`, `prim_compat.hpp` (device-TU-only CUB/rocPRIM shim), `duckdb_semantics.hpp`, `scratch_arena_pool.*`, `fast_pool.*`, GPU codecs (`gpu_codec_*`, `gpu_zstd.*`), and branch-free tensor primitives (`primitives_*.hip`, `device_pool_alloc.hip`).
  - `engine/storage/`: compressed adaptive GPU column store (`column_store_*`), `fixed_comp_*`, `varchar_native_*`, and `.tzdb` (`TZDB0001`) codecs (`tzdb_*`).
  - `engine/expr/`, `engine/string/`: EXPR engine (`E0`–`E5`) and S1–S5 String engine.
  - `engine/ops/{agg,join,sort,window,setop}/`: GroupBy (`A0`–`A8` + 3 resident fixed-agg fast paths), Hash Join (`J1`–`J6` + SIP Bloom), multi-key Sort/Top-N, Window & QUALIFY, SetOps.
  - `engine/tilelang/`: **5 active TileLang PrimFuncs** (`fused_ops.py`), offline generator (`generate_kernels.py`), `tl_runtime.hpp`, and committed `generated_kernels.{hpp,cu,hip}`.
  - `engine/server/`: minimal zero-GIL C++17 HTTP/1.1 TSV server (`tenzza_server.cpp`, header `X-Tenzza-Elapsed`).
  - `engine/tests/`: C++23 forward-compatibility canary (`canary_cxx23.cpp`).
- `extension/`: DuckDB 1.3.0 extension (`EXT_NAME=tenzza` -> `tenzza.duckdb_extension`), strict `-std=c++11`, zero patches to `third_party/duckdb/`:
  - `extension/src/`: `tenzza_extension.cpp`, `tenzza_optimizer_hook.cpp`, pruned 26-column read-only `tenzza_status()` (dynamic `max_cpu_cores`), `tenzza_execution_mode.cpp`, `tenzza_support.cpp`.
  - `extension/src/{planner,executor,storage,abi}/`: `Fragment IR`, `FragmentPushdown`, `PlanJsonSerializer`, `KernelRegistry`, `PhysicalGpuFragment{Source,Operator}`, pluggable storage (`DuckDBSegmentAdapter`, `.tzdb`, `ParquetDirectAdapter`, `VortexDirectAdapter`), 9-column `tenzza_storage_stats()`, and pure-C11 ABI loaders.
  - `extension/tests/`: 9 modern C++ `ctest` targets.
- `python/tenzza/`: pure-Python DuckDB-first package with zero external Python tensor runtime dependencies (`tenzza.enable`, `load`, `connect`, `status`, `storage_stats`, `pin`, `unpin`, shared `_probe.py`, and `tenzza sql` CLI).
- `verification/`: 7-pillar verification platform sharing `verification/core/`:
  - `differential/`, `plan_fuzz/`, `variants/` (with additive-only `regressions/`), `chaos/`, `generalization/`, `workloads/{tpch,clickbench}/`, and `perf_gate/`.
- `tests/`: core Python contract, CLI, CI guard, packaging, concurrency, SQL fuzz, `tests/c_abi/` (9 pure-native C ABI tests), and `tests/test_tilelang_kernels.py`.
- `scripts/`: CI guards (`scripts/ci/{check_anti_hack,check_rocm_portability,check_code_hygiene,check_tilelang_codegen}.py`), packaging verifier (`scripts/build/verify_packaging.py`), autonomous evolution tools (`scripts/evolve/{profile_workload,verify_candidate}.py`), and chart renderer (`scripts/render_readme_charts.py`).
- `benchmarks/clickbench/`: upstream `ClickHouse/ClickBench` drop-in suite (`BENCH_TENZZA_*`, `X-Tenzza-Elapsed`, `"tuned": "no"`, `flags=0x0`), 3-stage tie-aware oracle (`verify_oracle.py`), random widening harness (`run_random_vs_clickhouse.py`), and historical archived JSONs (`results/`).
- `docs/`: architecture, roadmap (M1–M7 + M8 Apple Silicon Metal/UMA), operator support matrix, SQL interface, extending-kernels guide, benchmarks, and troubleshooting.

## Setup, Build, and Run

Use Linux `x86_64`, Python 3.11+, and minimal `requirements.txt` (`duckdb==1.3.0`, `numpy==1.26.4`, `pandas==2.3.3`, `sqlglot==30.41.0`, zero external Python tensor runtimes):

```bash
make setup              # idempotent minimal .venv + editable tenzza + pinned DuckDB v1.3.0
make build              # builds engine/ (C++20, 0-warn), extension/ (C++11, GEN=ninja), tenzza_server
make verify-packaging   # verifies $ORIGIN RPATH, 0 heavy DT_NEEDED, >=100 tenzza_* exports
make lint               # anti-hack, ROCm portability, code hygiene, TileLang AST sync (REQUIRE_CODEGEN=0)
make lint REQUIRE_CODEGEN=1 CODEGEN_PYTHON=.venv-codegen/bin/python  # byte-exact 5/5 TileLang verify
make -C engine canary-cxx23  # 0-warning C++23 check over all 12 headers + tenzza_server + canary
```

Exercise the public interface with `import tenzza; tenzza.enable()` or `.venv/bin/tenzza sql --show-status`; never add production hand-written query pipelines.

## Hard Engineering, Hygiene, and Purity Rules

1. **Zero-Allowlist Code Hygiene (`scripts/ci/check_code_hygiene.py`)**:
   - **Hard `<= 2,500` LOC cap** (soft target `<= 1,500`) on ALL `.h`, `.hpp`, `.cpp`, `.hip`, `.cu`, and `.py` files across `engine/`, `extension/`, `python/tenzza/`, `verification/`, `tests/`, `scripts/`, and `benchmarks/clickbench/` (incl. `engine/tilelang/generated_*.{cu,hip,hpp}`; zero allowlist).
   - **0 `.inc` files**, **0 `CR` (`\r`) bytes**, **0 opaque `_a`/`_b`/`_c` filename suffixes**, **0 legacy prefixes**, **0 external Python tensor runtime imports** (enforced via Python AST so string assertions pass), and **0 hardcoded 8-core CPU thread caps** (compute dynamically via `std::thread::hardware_concurrency()` / `os.cpu_count()` + `TENZZA_MAX_CPU_THREADS`).
2. **Anti-Hack Purity (`scripts/ci/check_anti_hack.py`)**: Never introduce benchmark names (`ClickBench`), wave labels, query IDs (`Q01..Q43`), or hardcoded benchmark table/column/literal checks into production trees (`engine/`, `extension/src/`, `python/tenzza/`). AMD wavefront hardware terms (`wave32`, `wave64`, `warpSize`) are permitted.
3. **AMD ROCm Portability (`scripts/ci/check_rocm_portability.py`)**: All `.hip` sources and GPU headers under `engine/` must use `hip*` APIs via `engine/runtime/gpu_compat.hpp` and `TENZZA_GPU_BACKEND_ROCM` / `TENZZA_GPU_BACKEND_CUDA`, avoid raw `cuda*` APIs, avoid CUDA-only warp-sync intrinsics (`__shfl*_sync`, `__ballot_sync`, `__syncwarp`) and hardcoded `0xffffffffu` masks, and avoid device spin-wait locks. Keep `engine/runtime/prim_compat.hpp` device-TU-only.
4. **TileLang Codegen Sync (`scripts/ci/check_tilelang_codegen.py`)**: Whenever `engine/tilelang/fused_ops.py` changes, regenerate `engine/tilelang/generated_kernels.{hpp,cu,hip}` via `CODEGEN_PYTHON` (`engine/tilelang/generate_kernels.py`) and verify byte-exact equality with `--verify-codegen`. Keep main `.venv` 100% free of external Python tensor runtimes.
5. **Single-GPU & Build Serialization**: Never run concurrent builds (`make`/`cmake`/`ninja`/`nvcc`/`hipcc`) or concurrent GPU jobs/benchmarks on the single local GPU. Parallel workers edit strictly disjoint write sets only.
6. **Strict Blind-SQL Zero-Leakage**: Never read, list, grep, or inspect any `*_sealed/` directory anywhere on the system.
7. **Compiler & DuckDB Standards**: `extension/` compiles as strict `-std=c++11` with zero patches to `third_party/duckdb/`; `engine/` `.hip`/`.cu` compiles as C++20 with 0 warnings; `engine/include/tenzza_*.h` compiles cleanly as strict `-std=c11 -Wall -Wextra -Werror -Wstrict-prototypes -Wpedantic` and `-std=c++23 -Wall -Wextra -Werror`.
8. **Autonomous Evolution Trust Boundary (`.agents/skills/tenzza-evolve/SKILL.md`)**: Always execute `scripts/evolve/verify_candidate.py` from the trusted `--base-repo` checkout (never from a candidate worktree), never edit protected paths (`scripts/ci/*`, `scripts/evolve/*`, `third_party/duckdb/*`, or existing tests), place Red-Team counterexamples strictly as additive files under `verification/variants/regressions/`, keep `max_generations <= 3`, and never auto-merge or `git push`.

## 4-Tier Verification Pyramid

Run the smallest relevant test first, then climb the 4-tier `Makefile` verification pyramid serially:

```bash
make lint REQUIRE_CODEGEN=0                              # static anti-hack, ROCm, hygiene, AST sync
make verify-quick                                        # Tier 1 (~1-2m): tests/, smoke differential, plan_fuzz, variants
make verify-full                                         # Tier 2 (~10m): 9 ctests, tests/, 6-profile differential, plan_fuzz, variants, chaos, generalization, TPC-H
make verify-nightly                                      # Tier 3 (~30-45m): verify-full + SQLGlot mutations, guided fuzz, 3-way cover, ddmin
make verify-weekly                                       # Tier 4 (~60m): 1M-row multi-thread (1,4,8,16) throughput/physical + 100M perf_gate
```

## Changes and Data Safety

Keep diffs focused, update docs in lockstep (`pytest -q tests/test_documentation.py`), and preserve `TZDB0001` binary compatibility and `benchmarks/clickbench/results/` history. Never commit `.venv*`, `engine/build*`, `engine/server/build/`, `extension/build/`, `website/`, generated datasets (`*.duckdb`, `*.tzdb`, `*.parquet`, `*.csv.gz`), or `.pyc` files. Never run `git push` without explicit user approval.
