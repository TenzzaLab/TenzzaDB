# Extending TenzzaDB with a New Fused GPU Kernel

This guide is the end-to-end engineering workflow for authoring, compiling, registering, instrumenting, and verifying a new coarse-grained fused GPU operator in **TenzzaDB *(formerly TQEX)*** — whether written by a human contributor or an automated kernel-research loop. *(Internal C ABI, file, and extension symbols retain the `tqex` prefix.)*

TenzzaDB uses **Oracle-verified Two-Tier Kernel Fusion** across both **NVIDIA CUDA** and **AMD ROCm HIP**:

- **Zero benchmark specialization**: Every operator must match **general SQL topology, column types, and encodings** — never table names, column names, query IDs, or hardcoded benchmark literals. This is enforced mechanically by `scripts/ci/check_anti_hack.py`.
- **Dual-backend portability (CUDA + AMD ROCm HIP)**: All hand-written GPU sources use `hip*` APIs through `native/src/tqex_gpu_compat.hpp`, and all TileLang PrimFuncs lower ahead-of-time (AOT) into both `.cu` and `.hip` with zero runtime Python/TVM/TileLang dependency in C++. Enforced by `scripts/ci/check_rocm_portability.py` and `scripts/ci/check_tilelang_codegen.py`.
- **DuckDB SQL Oracle verification**: Every new operator must match DuckDB 1.3.0 row-for-row (including NULLs, empty strings, duplicates, overflow/128-bit sums, and tie-aware Top-N boundaries) across both unit tests and randomized differential fuzzing.

---

## Prerequisites

Prepare the repository once from the repo root:

```bash
make setup
make build
```

If you are authoring TileLang PrimFuncs (Step 1A), ensure `tilelang` is installed in `.venv` (`.venv/bin/python -c "import tilelang; print(tilelang.__version__)"`). If you are authoring a portable HIP operator (Step 1B), no `tilelang` dependency is required.

---

## Step 1: Author the GPU Kernel (TileLang PrimFunc or Portable HIP)

Choose **Option A** when the kernel fits a structured tiled/block-reduction GPU compute pattern (TileLang generates both CUDA and AMD HIP automatically), or **Option B** when the operator needs custom lock-free GPU data structures (hash tables, Bloom sketches, ZoneMap-pruned gather, or multi-stage resident pipelines).

### Option A: Author a TileLang PrimFunc (`native/tilelang/tcr_fused_ops.py`)

1. Open `native/tilelang/tcr_fused_ops.py` and add a builder function `make_tcr_<operator_name>()` returning a `@T.prim_func`.
2. Keep the kernel wave32/wave64 safe (no hardcoded 32-thread warp-mask assumptions) and free of benchmark identifiers.
3. Append a 3-tuple `(kernel_name, builder_fn, smem_bytes)` to the top-level `ALL_KERNELS` list in `native/tilelang/tcr_fused_ops.py`:

```python
ALL_KERNELS = [
    ...,
    ("tcr_res_my_new_op", make_tcr_res_my_new_op, 2048),
]
```

4. Add a host-side launcher wrapper and export it through the appropriate C ABI table:
   - Resident GPU column-store operator: declare in `native/include/tqex_gpu_column_store_c_api.h` (`struct GpuColumnStoreAPI`), implement in `native/src/tqex_gpu_column_store.hip` or one of the operator-family `.hip` files (`tqex_gpu_grouped_distinct_pair.hip`, `tqex_gpu_string_grouped_agg.hip`, `tqex_gpu_filtered_topn_grouped.hip`, `tqex_gpu_grouped_multi_agg.hip`), and share internal helpers via `native/src/tqex_gpu_column_store_internal.hpp`.
   - Streaming pinned-async TileLang operator: declare in `native/include/tqex_tcr_fused_c_api.h` and implement in `native/src/tqex_tcr_fused_api.hip` or `native/src/tqex_tcr_string_fused_api.hip`.

### Option B: Author a Portable HIP Operator (`native/src/`)

1. Include `native/src/tqex_gpu_compat.hpp` (or `native/src/tqex_gpu_column_store_internal.hpp`, which includes `tqex_tl_tcr_generated.hpp` and `tqex_gpu_compat.hpp`).
2. Follow the strict **AMD ROCm portability rules** checked by `scripts/ci/check_rocm_portability.py`:
   - Use `hipMalloc`, `hipFree`, `hipMemcpyAsync`, `hipMemsetAsync`, `hipStream_t`, `hipEvent_t`, `hipDeviceGetAttribute` — **never** direct `cuda*` runtime APIs or `#include <cuda_runtime.h>`.
   - **Never** use CUDA-only warp intrinsics (`__shfl_sync`, `__ballot_sync`, `__any_sync`, `__all_sync`, `__syncwarp`) or hardcoded 32-bit warp masks (`0xffffffffu`). Use shared-memory block reductions and `__syncthreads()` so kernels execute identically on NVIDIA warp-32 and AMD wave32/wave64 hardware.
   - **Never** use device-side spin-wait locks (which deadlock under SIMT scheduling across both CUDA and ROCm); use lock-free atomics with explicit `unsigned long long` casts for 64-bit atomics.
   - Keep zero LibTorch dependencies in `libtqex_rocm_fast.so` operators so resident/fused paths load without initializing LibTorch.
3. If you add a new `.hip` translation unit under `native/src/`, register it in **all three** GPU source lists in `native/CMakeLists.txt` (ROCm `tqex_rocm_fast`, ROCm `tqex_libtorch`, and CUDA `tqex_rocm_fast` / `tqex_libtorch` target lists).
4. Expose only plain C structs and function pointers in `native/include/` — never expose LibTorch or DuckDB C++ objects across the C ABI boundary.

---

## Step 2: Regenerate Dual-Backend CUDA & AMD ROCm HIP Sources

Whenever `native/tilelang/tcr_fused_ops.py` changes, run the AOT code generator:

```bash
.venv/bin/python native/tilelang/generate_kernels.py
```

This deterministically lowers every entry in `ALL_KERNELS` for both NVIDIA CUDA and AMD ROCm HIP (`gfx1100+`) and rewrites all three committed artifacts:

- `native/src/tqex_tl_tcr_generated_cuda.cu`
- `native/src/tqex_tl_tcr_generated_hip.hip`
- `native/src/tqex_tl_tcr_generated.hpp` (`kSmem_<name>` constants + `#ifdef TQEX_GPU_BACKEND_ROCM` / `#else` `extern "C" __global__` declarations)

Verify codegen sync immediately:

```bash
.venv/bin/python scripts/ci/check_tilelang_codegen.py --verify-codegen
```

`--verify-codegen` lowers all PrimFuncs into an isolated temporary directory and asserts byte-exact equality against the committed `.cu`, `.hip`, and `.hpp` files (and fails loudly with exit code `2` if `tilelang` is unavailable). In CPU-only CI (without `tilelang`), `scripts/ci/check_tilelang_codegen.py` AST-parses `ALL_KERNELS` and validates 1-to-1 symbol, shared-memory constant, and cross-backend signature parity.

---

## Step 3: Register the General Matcher, Telemetry & Support Matrix

1. **Match general SQL topology, types, and encodings — never benchmark identifiers**:
   - Wire the backend loader symbol in `duckdb_extension/src/tqex/native_aggregate_backend.cpp` (if introducing a new C ABI entrypoint).
   - Add a general shape/type/encoding dispatcher in the appropriate `duckdb_extension/src/tqex/execution/*.inc` file (e.g., `tl_fused_scan.inc`, `gpu_grouped_distinct_pair_scan.inc`, `gpu_string_grouped_scan.inc`, `gpu_filtered_topn_grouped_scan.inc`, or a new operator-family `.inc` file included by `duckdb_extension/src/tqex/physical_tqex_execution.cpp`).
   - Guard persistent GPU column-store lookups with `TqexGpuStoreEnabled()` and `TqexIsReadOnlyCheckpointedTable(ctx, dt)` (`gpu_column_store_loader.inc`) so writable tables never observe stale resident data.
   - Return `false` cleanly whenever any precondition is unmet so execution falls through seamlessly to the composable `tcr_pipeline` implementation (which remains the exact A/B reference path).

2. **Instrument `kernel_tier` and `operator_family` telemetry**:
   - Right before returning `true` / `SourceResultType::FINISHED` from your fused fast path, record the execution tier and general SQL operator-family name:

```cpp
if (hook_state) {
    hook_state->RecordExecutionPath("fused", "<your_general_operator_family>");
}
```

   - Inside `.inc` helpers that receive `TqexExecutionSourceState &state`, call `if (state.hook_state_ref) { state.hook_state_ref->RecordExecutionPath("fused", "<your_general_operator_family>"); }`.
   - Use a descriptive, benchmark-free `snake_case` operator-family identifier (e.g., `grouped_fixed_distinct_topn`, `filtered_order_topn`).

3. **Update `docs/operator-support-matrix.md`**:
   - Add your new C ABI symbol(s), TileLang kernel name(s), dispatcher function, exact `operator_family`, SQL pattern, supported types/encodings, and `--read-only` residency rules to [docs/operator-support-matrix.md](operator-support-matrix.md).

4. **Add targeted unit tests**:
   - Add direct GPU C ABI tests (NULLs, empty tables, boundary widths, duplicates, tie stability) in `native/tilelang/test_tcr_fused_ops.py` (or the matching `test_workloads/clickbench/test_libtorch_*_c_api.py` suite).
   - Add end-to-end SQL coverage (asserting exact DuckDB oracle match, `kernel_tier == "fused"`, expected `operator_family`, `native_physical_children == 0`, and `cpu_fallback_executions == 0`) in `test/test_sql_cli.py` or a focused `test_workloads/clickbench/test_*.py` test.

---

## Step 4: Run the Full Verification Gate

Build and run all mandatory static, C++, Python, kernel, and differential-fuzz gates before opening a PR:

```bash
# 1. Build native library (auto-detects local GPU SM arch) and DuckDB extension
make build

# 2. Run all static & codegen guards:
#    - scripts/ci/check_anti_hack.py
#    - scripts/ci/check_rocm_portability.py
#    - scripts/ci/check_tilelang_codegen.py --verify-codegen (when tilelang is installed)
make lint
# Or enforce live TileLang codegen verification explicitly:
make lint REQUIRE_CODEGEN=1

# 3. Verify C++23 forward-compatibility canary (warning-clean)
make -C native canary-cxx23

# 4. Run native C ABI tests and core Python contract/CLI/fuzz/ClickBench/TPC-H suites
make test

# 5. Run direct TileLang + GPU Column Store operator unit tests
.venv/bin/python native/tilelang/test_tcr_fused_ops.py

# 6. Run GPU Random Schema & SQL Differential Fuzzer against DuckDB oracle (zero fallback)
TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:0 .venv/bin/python -m pytest -q test/test_random_sql_fuzz.py

# 7. Run GPU CLI observability & ad-hoc Parquet SQL verification
TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:0 .venv/bin/python -m pytest -q test/test_sql_cli.py
```

### Checklist Before Submitting

- [ ] `make lint REQUIRE_CODEGEN=1` exits `0` (0 anti-hack violations, 0 ROCm portability violations, byte-exact TileLang codegen sync).
- [ ] `make -C native canary-cxx23` exits `0` with zero warnings.
- [ ] `make test` and `.venv/bin/python native/tilelang/test_tcr_fused_ops.py` exit `0`.
- [ ] `TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:0 .venv/bin/python -m pytest -q test/test_random_sql_fuzz.py` exits `0` with zero oracle mismatches and zero fallbacks.
- [ ] `tenzza sql --show-status` (or `tqex sql --show-status`) reports `"kernel_tier": "fused"` and the documented `"operator_family"` for your new operator without breaking `tqex_hook_status()` double-read or interleaved `PREPARE`/`EXECUTE` invariants.
- [ ] `docs/operator-support-matrix.md` documents the new C ABI symbol, dispatcher, and `operator_family`, and `.venv/bin/python -m pytest -rs test/test_documentation.py` exits `0`.
