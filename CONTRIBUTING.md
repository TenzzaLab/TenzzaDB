# Contributing

Thanks for contributing to **TenzzaDB**. By submitting a contribution, you agree to license your original contribution under [MITNAR-1.0](LICENSE). For new files, use `SPDX-License-Identifier: LicenseRef-MITNAR-1.0`. Preserve existing notices and mark modifications to separately licensed files as described in [NOTICE](NOTICE).

---

## Core Design Boundaries

TenzzaDB accepts arbitrary standard SQL and preserves clear engine ownership boundaries:

- **SQL is the only public input**: Never add production hand-written query pipelines or query-ID / schema-name specialization.
- **Zero-copy native GPU execution**: Whole-query and leaf-subtree GPU plans run natively through `PhysicalGpuFragment` with fail-safe CPU fallback in `auto` mode.
- **Fail-closed `tenzza_required=true`**: Unsupported plans under `tenzza_required=true` must fail with a stable `TenzzaSupportCode` (`NATIVE_PLAN_UNAVAILABLE`, `UNSUPPORTED_EXPRESSION`, etc.) instead of silently falling back to DuckDB.
- **Oracle-verified execution**: Every GPU operator, fused fast path, and compressed execution path must match DuckDB 1.3.0 row-for-row across NULLs, empty strings, duplicates, overflow boundaries, and ties.
- **Pure-C11 ABI & Dual-Backend Portability**: Keep the 12 public ABI headers in `engine/include/tenzza_*.h` pure C11 and vendor-agnostic (`TenzzaStream`, zero third-party tensor runtime or DuckDB C++ objects), keep GPU `.hip` files portable across NVIDIA CUDA and AMD ROCm HIP via `engine/runtime/gpu_compat.hpp`, keep every source file `<= 2,500` LOC (0 `.inc`, pure LF), and keep TileLang generated files byte-exact with `engine/tilelang/fused_ops.py`.

---

## Repository Component Map

| Area | Path | Responsibility |
|---|---|---|
| Build & workflow | `Makefile`, `pyproject.toml` | One-command `setup`, `build`, `verify-packaging`, `lint`, `verify-quick`, `verify-full`, `verify-nightly`, `verify-weekly`, `bench-clickbench`, `clean`, and `tenzza` CLI |
| Public SQL API & CLI | `python/tenzza/` | Connection configuration, native GPU probe (`_probe.py`), CLI formatting & error hints |
| DuckDB integration | `extension/src/` | Optimizer hook, 26-column `tenzza_status()`, fragment planner (`planner/`), GPU executor (`executor/`), TZDB storage (`storage/`), C ABI loader (`abi/`) |
| Native GPU engine | `engine/` | Pure-C11 ABI (`include/tenzza_*.h`), runtime/codec/primitives (`runtime/`), resident column store & TZDB (`storage/`), expression/string/operator kernels (`expr/`, `string/`, `ops/`), offline TileLang (`tilelang/`), minimal HTTP server (`server/`) |
| Verification platform | `verification/` | 7-pillar verification: `differential/`, `plan_fuzz/`, `variants/`, `chaos/`, `generalization/`, `workloads/` (TPC-H & ClickBench), `perf_gate/` |
| ClickBench official suite | `benchmarks/clickbench/` | Drop-in `ClickHouse/ClickBench` suite, tie-aware SQL oracle (`verify_oracle.py`), `ClickBench/random/` harness |
| CI purity & sync guards | `scripts/ci/`, `scripts/build/` | `check_anti_hack.py`, `check_rocm_portability.py`, `check_code_hygiene.py`, `check_tilelang_codegen.py`, `verify_packaging.py` |
| Core tests | `tests/` | Core SQL, C ABI (`tests/c_abi/`), TileLang, CLI, documentation, and CI guard suites |

Start with [docs/README.md](docs/README.md), [docs/architecture.md](docs/architecture.md), [docs/operator-support-matrix.md](docs/operator-support-matrix.md), and [docs/extending-kernels.md](docs/extending-kernels.md).

---

## Setup & Build

Use Linux, Python 3.11+, a C++20 compiler, and CUDA or AMD ROCm for GPU builds:

```bash
# Idempotently create minimal .venv (zero external tensor runtimes), install deps + editable `tenzza` CLI, and clone pinned DuckDB v1.3.0
make setup

# Build libtenzza_engine.so, tenzza.duckdb_extension, and tenzza_server
make build

# Verify packaging ($ORIGIN RPATH, 0 heavy runtime deps, exported tenzza_* ABI symbols)
make verify-packaging

# Run C++23 forward-compatibility canary (must remain warning-clean)
make -C engine canary-cxx23
```

To target a specific CUDA SM architecture, pass `CUDA_ARCH_LIST=8.9` (or `TENZZA_RELEASE_FATBIN=ON` for multi-SM release fatbins).

---

## Adding a Fused GPU Kernel or Native Operator

Follow the step-by-step workflow in **[docs/extending-kernels.md](docs/extending-kernels.md)**:

1. Author a TileLang PrimFunc in `engine/tilelang/fused_ops.py` or a portable HIP operator under `engine/` using `engine/runtime/gpu_compat.hpp`.
2. If touching TileLang kernels, regenerate `engine/tilelang/generated_kernels.{hpp,cu,hip}` and verify byte-exact sync via `make lint REQUIRE_CODEGEN=1 CODEGEN_PYTHON=<venv-with-tilelang>`.
3. Wire lowering and execution under `extension/src/planner/` and `extension/src/executor/` with fail-closed `tenzza_required=true` diagnostics.
4. Add unit, differential, and Oracle-parity tests under `tests/` and `verification/`.

---

## Pre-PR Verification Checklist

Before opening a pull request, run:

```bash
make lint
make verify-packaging
make -C engine canary-cxx23
make verify-quick
```

For deeper changes touching kernels, planner, or storage, also run `make verify-full`.
