# Extending TenzzaDB with a New GPU Kernel or Physical Variant

This guide is the end-to-end engineering workflow for authoring, compiling, registering, instrumenting, and verifying a new GPU kernel or physical variant in **TenzzaDB** — whether authored directly by a contributor or evolved via the **SkySynth 5-Role `tenzza-evolve` Skill**.

TenzzaDB's **4-Tier Performance Architecture** enforces four non-negotiable engineering rules across NVIDIA CUDA and AMD ROCm HIP:
- **Zero benchmark specialization (`scripts/ci/check_anti_hack.py`)**: Match only general SQL topology, column types, encodings, and cost features — never dataset/table/column names, query IDs, wave labels, or hardcoded benchmark literals.
- **Dual-backend portability (`scripts/ci/check_rocm_portability.py`)**: Author hand-written GPU kernels in `.hip` using `hip*` APIs via `engine/runtime/gpu_compat.hpp`, macro guards `TENZZA_GPU_BACKEND_ROCM` / `TENZZA_GPU_BACKEND_CUDA`, and device-TU-only `engine/runtime/prim_compat.hpp` for CUB/rocPRIM. Avoid raw `cuda*` APIs, CUDA-only warp-sync intrinsics (`__shfl*_sync`, `__ballot_sync`, `__syncwarp`), hardcoded `0xffffffffu` masks, and device spin-locks.
- **Zero-allowlist code hygiene (`scripts/ci/check_code_hygiene.py`)**: Keep every `.h`/`.hpp`/`.cpp`/`.hip`/`.cu`/`.py` file `<= 2,500` LOC (soft target `<= 1,500`), `0` `.inc` files, `0` `CR` bytes, `0` `_a`/`_b`/`_c` opaque suffixes, `0` legacy prefixes, `0` external Python tensor runtime imports, and `0` hardcoded 8-core thread caps.
- **Pure-native C++20 / C++11 / Pure-C11 ABI**: Keep all cross-ABI types inside the 12 pure-C11 headers (`engine/include/tenzza_*.h`, zero vendor stream/event types), compile `engine/` with 0 warnings at C++20 + C++23 canary (`make -C engine canary-cxx23`), and compile `extension/` as strict `-std=c++11` with zero patches to `third_party/duckdb/`.

---

## Step 1: Author the GPU Kernel (TileLang AOT or Portable HIP)

### Option A: Offline TileLang PrimFunc (`engine/tilelang/fused_ops.py`)
Use TileLang ONLY for dense tile/vector/block-reduction kernels where offline AOT lowering pays off:
1. Add a wave32/wave64-safe `@T.prim_func` builder `make_tl_<op_name>()` in `engine/tilelang/fused_ops.py` and register `(name, builder_fn, smem_bytes)` in `ALL_KERNELS`.
2. Regenerate dual-backend artifacts using an isolated codegen interpreter (`CODEGEN_PYTHON`, keeping `.venv` 100% free of external Python tensor runtimes):
   ```bash
   .venv-codegen/bin/python engine/tilelang/generate_kernels.py
   ```
   This emits `engine/tilelang/generated_kernels.{hpp,cu,hip}` guarded by `#ifdef TENZZA_GPU_BACKEND_ROCM` (each `<= 2,500` LOC).
3. Verify byte-exact sync immediately:
   ```bash
   make lint REQUIRE_CODEGEN=1 CODEGEN_PYTHON=.venv-codegen/bin/python
   ```

### Option B: Portable HIP Operator (`engine/{runtime,storage,expr,string,ops}/`)
1. Include `engine/runtime/gpu_compat.hpp` and `engine/runtime/duckdb_semantics.hpp` (`NaN == NaN` in group/join/set-op, `NaN > +Inf` in sort, `-0.0 == +0.0`, DuckDB division/modulo & overflow semantics). Include `engine/runtime/prim_compat.hpp` strictly from `.hip` device TUs.
2. Allocate temporary GPU workspaces via `ScratchArenaPool` (or M2 `MemoryArbitrator`) respecting the strict lock-order hierarchy (`upload_stripes[ascending] -> PinnedRingPool::slot_mu -> ExecContextSlot lease -> Store().mu`).
3. Register the new `.hip` TU in the domain's auto-globbed `engine/cmake/mod_<domain>.cmake` fragment (keeping every TU `<= 2,500` LOC).
4. Declare pure-C entrypoints in the matching `engine/include/tenzza_<domain>_api.h` header (keeping `tenzza_storage_api.h` strictly free of operator slots).

---

## Step 2: Wire Extension Loader, `KernelRegistry` & Telemetry

1. Resolve the new `tenzza_*` symbol in `extension/src/abi/` (strict `-std=c++11`).
2. Register a declarative `PhysicalKernelDescriptor` in `extension/src/planner/kernel_registry.cpp` under one of the 10 bounded `LogicalOpClass`es with general `is_eligible` and microsecond cost estimation, honoring `TENZZA_FORCE_VARIANT=<variant_id>` for Level-1 oracle testing.
3. Guard string ops with `StringType::GetCollation(type).empty()` (fail-closed on non-binary collations) and record telemetry (`physical_variant`, `kernel_tier`, `operator_family`).
4. Update [docs/operator-support-matrix.md](operator-support-matrix.md) and `tests/test_documentation.py` in lockstep.

---

## Step 3: Run Verification Gates

Run checks serially on the single GPU:

```bash
make build
make verify-packaging
make lint REQUIRE_CODEGEN=1 CODEGEN_PYTHON=.venv-codegen/bin/python
make -C engine canary-cxx23
ctest --test-dir extension/build/release/extension/tenzza --output-on-failure
make verify-quick
make verify-full
```

---

## Step 4: Autonomous Kernel Evolution (`tenzza-evolve` SkySynth 5-Role Loop)

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/self-evo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/self-evo-light.svg">
  <img alt="TenzzaDB self-evolving GPU kernel optimization loop" src="assets/self-evo-light.svg" width="860">
</picture>
</div>

TenzzaDB ships the **SkySynth 5-Role Autonomous Kernel Evolution Skill** at [`.agents/skills/tenzza-evolve/SKILL.md`](../.agents/skills/tenzza-evolve/SKILL.md) backed by trusted-base tooling in `scripts/evolve/`:

1. **`Profiler` (`scripts/evolve/profile_workload.py`)**: Profiles SQL workloads via `tenzza_status()` and `tenzza_storage_stats()`, emitting a leakage-free JSON hotspot dossier grouped by `(logical_op_class, physical_variant, operator_family, fallback_reason)`.
2. **`Synthesizer-1..K`**: Develops portable CUDA/ROCm candidate kernels in isolated Git worktrees.
3. **`Red-Team Auditor`**: Attacks candidates via `verification/plan_fuzz/` + `ddmin` minimizer and boundary inputs, locking minimized regressions strictly as additive files under `verification/variants/regressions/`.
4. **`Evaluator` (`scripts/evolve/verify_candidate.py` — Trusted-Base Only)**: Executes strictly from `--base-repo` (never from `--candidate-worktree`), enforcing protected-path diff policy (`scripts/ci/*`, `scripts/evolve/*`, `third_party/duckdb/*`, and existing tests immutable), Gate 1 (`check_anti_hack.py`, `check_rocm_portability.py`, `check_code_hygiene.py`, `check_tilelang_codegen.py`, `engine` + `canary-cxx23` + `extension` build, `tests/test_documentation.py`), Gate 2 (`TENZZA_FORCE_VARIANT` Level-1 oracle parity), Gate 3 (unseen `plan_fuzz` + rename invariance with `TENZZA_FORCE_VARIANT` unset and `candidate_hit_count > 0`), and Gate 4 (measured GPU speedup + zero regression).
5. **`Evolution Coordinator`**: Bounds search to `max_generations <= 3` with human-in-the-loop branch handoff (never auto-merges or runs `git push`).

Verify evolution guardrails with `.venv/bin/pytest -rs tests/test_evolve_guardrails.py`.
