# Extending TenzzaDB with a New GPU Kernel or Physical Variant

This guide is the end-to-end engineering workflow for authoring, compiling, registering, instrumenting, and verifying a new GPU kernel or physical variant in **TenzzaDB *(formerly TQEX)*** — whether written by a human contributor or evolved autonomously via the **SkySynth 5-Role `tenzza-evolve` Skill**. *(Internal C ABI, file, and extension symbols retain the `tqex` prefix.)*

TenzzaDB uses an Oracle-verified **Three-Tier Execution Architecture** (Tier 1: Compressed-Domain Native Fast Kernels; Tier 2: Declarative TileLang AOT Fused Templates & Bytecode/Micro-Tile Expr Engine; Tier 3: Zero-LibTorch Native TCR Primitives & Composable RA on CUB/rocPRIM) across both **NVIDIA CUDA** and **AMD ROCm HIP**:

- **Zero benchmark specialization**: Every operator must match **general SQL topology, column types, encodings, and cost features** — never dataset names, table/column names, query IDs, or hardcoded benchmark literals. Enforced recursively across all production trees (including `.cuh` and `native/server/`) by `scripts/ci/check_anti_hack.py`.
- **Dual-backend portability (CUDA + AMD ROCm HIP)**: All hand-written GPU sources use `hip*` APIs through `native/src/tqex_gpu_compat.hpp` (or CUB/rocPRIM strictly via device-TU-only `native/runtime/tcr_prim_compat.hpp`), name device headers `.hpp`, and lower all TileLang PrimFuncs ahead-of-time (AOT) into both `.cu` and `.hip` with zero runtime Python/TVM/TileLang dependency in C++. Enforced by `scripts/ci/check_rocm_portability.py` and `scripts/ci/check_tilelang_codegen.py`.
- **Zero-LibTorch Fast-Only Linkage**: All new GPU kernels compile exclusively into `libtqex_rocm_fast.so` (`_tqex_fast_only_gpu_sources` in `native/cmake/gpu_sources.cmake` or a modular `native/cmake/mod_*.cmake` fragment), keeping frozen `libtqex_libtorch.so` untouched for CPU-only CI.
- **DuckDB 1.3.0 SQL Oracle verification**: Every new variant must match DuckDB 1.3.0 row-for-row (including `NULL` vs `""`, `NaN == NaN` / `NaN > +Inf`, `-0.0 == +0.0`, `INT64_MIN`/`INT64_MAX`, 128-bit/decimal overflow, `COLLATE NOCASE` fail-closed, and tie-aware Top-N boundaries) across Level-1 forced-variant tests and Level-2/3 randomized differential fuzzing.

---

## Prerequisites

Prepare the repository once from the repo root:

```bash
make setup
make build
```

If you are authoring TileLang PrimFuncs (Step 1A) or running `tenzza-evolve`, ensure `tilelang` is installed in `.venv` (`.venv/bin/python -c "import tilelang; print(tilelang.__version__)"`). If you are authoring a portable HIP kernel (Step 1B), no `tilelang` dependency is required.

---

## Step 1: Author the GPU Kernel (TileLang PrimFunc or Portable HIP)

Choose **Option A** when the kernel fits a structured tiled/block-reduction GPU compute pattern (TileLang generates both CUDA and AMD HIP automatically), or **Option B** when the operator needs custom lock-free GPU data structures (hash tables, Bloom sketches, radix partitioning, ZoneMap-pruned gather, or CUB/rocPRIM collectives).

### Option A: Author a TileLang PrimFunc (`native/tilelang/tcr_fused_ops.py`)

1. Open `native/tilelang/tcr_fused_ops.py` and add a builder function `make_tcr_<operator_name>()` (or `make_tl_expr_<operator_name>()`) returning a `@T.prim_func`.
2. Keep the kernel wave32/wave64 safe (no hardcoded 32-thread warp-mask assumptions) and free of benchmark identifiers.
3. Append a 3-tuple `(kernel_name, builder_fn, smem_bytes)` to the top-level `ALL_KERNELS` list in `native/tilelang/tcr_fused_ops.py`:

```python
ALL_KERNELS = [
    ...,
    ("tcr_res_my_new_op", make_tcr_res_my_new_op, 2048),
]
```

4. Expose a pure-C launcher wrapper in the matching `native/include/tqex_*_c_api.h` header (zero CUDA/HIP/CUB/rocPRIM/LibTorch/DuckDB C++ types).

### Option B: Author a Portable HIP Operator (`native/{tcr,string_engine,expr_engine,kernels,runtime}/`)

1. Include `native/src/tqex_gpu_compat.hpp` and (for DuckDB 1.3.0 semantic helpers) `native/runtime/duckdb_semantics.hpp`. If using CUB/rocPRIM collectives, include `native/runtime/tcr_prim_compat.hpp` **strictly from `.hip` device translation units** — never from host `.cpp` files compiled under `canary-cxx23`.
2. Allocate temporary GPU workspaces through `ScratchArenaPool` (`native/runtime/scratch_arena_pool.hpp`) respecting the strict lock-order hierarchy (`upload_stripes[ascending] -> PinnedRingPool::slot_mu -> ExecContextSlot lease -> Store().mu`).
3. Follow all **AMD ROCm portability rules** checked by `scripts/ci/check_rocm_portability.py`:
   - Use `hipMalloc`, `hipFree`, `hipMemcpyAsync`, `hipMemsetAsync`, `hipStream_t`, `hipEvent_t`, `hipDeviceGetAttribute` — **never** direct `cuda*` runtime APIs or `#include <cuda_runtime.h>`.
   - **Never** use CUDA-only warp intrinsics (`__shfl_sync`, `__ballot_sync`, `__any_sync`, `__all_sync`, `__syncwarp`) or hardcoded 32-bit warp masks (`0xffffffffu`).
   - **Never** use device-side spin-wait locks; use lock-free atomics with explicit `unsigned long long` casts for 64-bit atomics.
   - Keep zero LibTorch dependencies so `libtqex_rocm_fast.so` executes in `FAST_ONLY` mode.
4. Register the new `.hip` translation unit under `_tqex_fast_only_gpu_sources` in `native/cmake/gpu_sources.cmake` (or a modular `native/cmake/mod_<name>.cmake` fragment), keeping every TU `<= 2,000` LOC target (`<= 2,500` LOC hard cap).
5. Expose only plain C structs and `_v1` function declarations in `native/include/tqex_*_c_api.h`.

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

`--verify-codegen` lowers all PrimFuncs into an isolated temporary directory and asserts byte-exact equality against the committed `.cu`, `.hip`, and `.hpp` files (failing closed with exit code `2` if `tilelang` is unavailable). In CPU-only CI (without `tilelang`), `scripts/ci/check_tilelang_codegen.py` AST-parses `ALL_KERNELS` and validates 1-to-1 symbol, shared-memory constant, and cross-backend signature parity.

---

## Step 3: Register the `PhysicalKernelDescriptor`, Telemetry & Support Matrix

1. **Wire the C ABI symbol & register a `PhysicalKernelDescriptor`**:
   - Wire any new C ABI symbol into the modular macro-table loader under `duckdb_extension/src/runtime/c_abi_bridge_*.cpp` (strict `-std=c++11`).
   - Register a declarative `PhysicalKernelDescriptor` in `duckdb_extension/src/runtime/kernel_registry.cpp` under one of the **10 bounded `LogicalOpClass`es** (`SCAN_FILTER`, `EXPR_EVAL`, `STRING_OP`, `GROUPED_AGG`, `UNGROUPED_AGG`, `HASH_JOIN`, `SORT_TOPN`, `WINDOW`, `SET_OP`, `LIMIT_OFFSET`) with a general `is_eligible` predicate and microsecond `estimate_cost_us` estimator so `KernelSelector` selects it naturally (and also supports `TQEX_FORCE_PHYSICAL_VARIANT=<variant_id>` for Level-1 oracle testing).
   - Guard persistent GPU column-store lookups with `TqexGpuStoreEnabled()` and `TqexIsReadOnlyCheckpointedTable(ctx, dt)`, and guard all string operations with `StringType::GetCollation(type).empty()` (fail-closed on `COLLATE NOCASE`).
   - Return `false` cleanly whenever any precondition is unmet so execution falls through seamlessly to the general Tier 3 TCR implementation.

2. **Instrument `kernel_tier`, `operator_family`, and `physical_variant` telemetry**:
   - Right before returning `true` / `SourceResultType::FINISHED` from your fused fast path, record the execution tier and general SQL operator-family name (which automatically resolves column 73 `physical_variant` through `KernelSelector`):

```cpp
if (hook_state) {
    hook_state->RecordExecutionPath("fused", "<your_general_operator_family>");
}
```

   - Use a descriptive, benchmark-free `snake_case` operator-family identifier and a dotted `physical_variant` ID (e.g., `agg.a1_smem_direct`, `str.s1_compressed`, `join.j4_semi_bloom`).

3. **Update `docs/operator-support-matrix.md` and `test/test_documentation.py`**:
   - Add any new public C ABI header to `DOCUMENTED_PUBLIC_C_API_HEADERS` in `test/test_documentation.py` and document every exported `_v1` symbol, `LogicalOpClass`, `operator_family`, `physical_variant`, and fail-closed rule in [docs/operator-support-matrix.md](operator-support-matrix.md).

4. **Add targeted unit and Level-1/2/3 oracle tests**:
   - Add direct GPU C ABI tests (NULLs, empty strings, `NaN`/`-0.0`, `INT64_MIN`/`INT64_MAX`, duplicates, `COLLATE NOCASE`, tie stability) in `verification/variant_oracle_matrix/` or `native/tilelang/test_tcr_fused_ops.py` (enforcing `config={"threads": "4"}` on any direct `duckdb.connect()`).
   - Add end-to-end SQL coverage asserting exact DuckDB 1.3.0 oracle parity, `kernel_tier`, `operator_family`, `physical_variant`, `native_physical_children == 0`, and `cpu_fallback_executions == 0`.

---

## Step 4: Run the Full Verification Gate

Build and run all mandatory static, C++, Python, kernel, and 3-level SQL generator gates:

```bash
# 1. Build native library, DuckDB extension, and zero-GIL C++ HTTP server
make build

# 2. Run all recursive static & codegen guards:
#    - scripts/ci/check_anti_hack.py
#    - scripts/ci/check_rocm_portability.py
#    - scripts/ci/check_tilelang_codegen.py --verify-codegen
make lint REQUIRE_CODEGEN=1

# 3. Verify C++23 forward-compatibility canary (0 warnings)
make -C native canary-cxx23

# 4. Run native C ABI tests and core Python contract/CLI/fuzz/documentation suites
make test
.venv/bin/pytest -rs test/test_documentation.py test/test_kernel_registry.py test/test_sql_generator_smoke.py

# 5. Run direct TileLang + GPU Column Store operator unit tests
.venv/bin/python native/tilelang/test_tcr_fused_ops.py

# 6. Run GPU Random Schema & SQL Differential Fuzzer against DuckDB oracle
TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:0 .venv/bin/python -m pytest -q test/test_random_sql_fuzz.py test/test_sql_cli.py
```

---

## Step 5: Autonomous Kernel Evolution (`tenzza-evolve` SkySynth 5-Role Loop)

TenzzaDB ships a self-contained **SkySynth 5-Role Autonomous Kernel Evolution Skill** at [`.agents/skills/tenzza-evolve/SKILL.md`](../.agents/skills/tenzza-evolve/SKILL.md) backed by trusted-base tooling in `scripts/evolve/`:

1. **`Profiler` (`scripts/evolve/profile_workload.py`)**: Profiles general SQL workloads (or structured traces) via `tqex_hook_status()` and `tqex_storage_stats()`, aggregating latency by `(logical_op_class, physical_variant, operator_family, fallback_reason)` into a sanitized JSON hotspot dossier with zero raw table/column/query-literal leakage.
2. **`Synthesizer-1..K`**: Spawns `K` isolated candidate implementations in portable worktrees under `${XDG_CACHE_HOME:-$HOME/.cache}/tenzza/worktrees/evolve-<id>-cand-{1..K}` registering new `PhysicalKernelDescriptor` variants or TileLang PrimFuncs.
3. **`Red-Team Auditor`**: Attacks every candidate using the 3-Level SQL Generator + Zeller `ddmin` Minimizer (`verification/sql_generator/`) and boundary inputs (`NULL`, `NaN`, `-0.0`, `INT64_MIN`, `COLLATE NOCASE`, duplicate chains, 256 MiB tight VRAM), committing minimized counterexamples strictly as **additive-only** regressions under `verification/variant_oracle_matrix/regressions/`.
4. **`Evaluator` (`scripts/evolve/verify_candidate.py` — Trusted-Base Only)**: Executes strictly from `--base-repo` (never from `--candidate-worktree`), enforcing:
   - **Pre-Check (Exit `2`)**: Fails closed if GPU or `tilelang` is unavailable or if invoked from an untrusted copy.
   - **Protected-Path Diff Policy (Exit `1`)**: Rejects any modification/addition/deletion under `scripts/ci/*`, `scripts/evolve/*`, `third_party/duckdb/*`, or modification/deletion of existing tests; permits additive-only files under `verification/variant_oracle_matrix/regressions/`.
   - **Gate 1**: Trusted `check_anti_hack.py`, `check_rocm_portability.py`, `check_tilelang_codegen.py --verify-codegen`, full build + `canary-cxx23` (0 warnings), and `test_documentation.py`.
   - **Gate 2**: Forced-variant Level-1 Oracle Parity (`TQEX_FORCE_PHYSICAL_VARIANT=<variant_id>`).
   - **Gate 3**: Unseen 3-Level SQL Generator + Table/Column Rename Invariance with `TQEX_FORCE_PHYSICAL_VARIANT` **UNSET**, asserting 0 mismatches AND `candidate_hit_count > 0`.
   - **Gate 4**: Hardware Speedup & Zero-Regression with `TQEX_FORCE_PHYSICAL_VARIANT` **UNSET**, asserting `candidate_hit_count > 0`, `speedup >= --min-speedup`, and zero regression.
   - **Auto-Cleanup (`--cleanup-rejected`)**: Automatically removes rejected worktrees and non-protected candidate branches.
5. **`Evolution Coordinator`**: Bounds search to **`max_generations <= 3`** and performs **human-in-the-loop candidate branch handoff** (never auto-merges, never `git push`es).

Verify the evolution guardrails locally at any time with:

```bash
.venv/bin/pytest -rs test/test_evolve_guardrails.py
```

### Checklist Before Submitting

- [ ] `make lint REQUIRE_CODEGEN=1` exits `0` (0 anti-hack violations, 0 ROCm portability violations, byte-exact TileLang codegen sync).
- [ ] `make -C native canary-cxx23` exits `0` with zero warnings.
- [ ] `make test` and `.venv/bin/python native/tilelang/test_tcr_fused_ops.py` exit `0`.
- [ ] `TQEX_TEST_DUCKDB_NATIVE_DEVICE=cuda:0 .venv/bin/python -m pytest -q test/test_random_sql_fuzz.py test/test_sql_generator_smoke.py` exits `0` with zero oracle mismatches.
- [ ] `tenzza sql --show-status` reports `"kernel_tier"`, `"operator_family"`, `"physical_variant"`, and merged `tqex_storage_stats()` fields (`storage_backend`, `io_transport`, `rg_pruned`, `rg_loaded`) without breaking double-read or interleaved `PREPARE`/`EXECUTE` invariants.
- [ ] `docs/operator-support-matrix.md` documents every new public C ABI symbol, variant, and `operator_family`, and `.venv/bin/python -m pytest -rs test/test_documentation.py test/test_evolve_guardrails.py` exits `0`.
