# Extension Owner Guidelines (`extension/`)

Subsystem contract for the DuckDB `v1.3.0` (C++11) / `v2.0.1` (C++17) extension (`extension/src/` and `extension/tests/`). Complements root `AGENTS.md`.

---

## 1. Internal Acyclic Architecture & Layer Boundaries (`SC-12`)

Data and control flow strictly top-down — **zero reverse includes** (enforced by `tests/test_arch_invariants.py`):

```text
DuckDB LogicalPlan
  -> extension/src/common/     Pure leaf flags (`ExecutionTier`, `TenzzaSchedulerPolicy` + `TENZZA_SCHEDULER` `SettingScope::LOCAL`)
  -> extension/src/compat/     Pure leaf RTTI-free cross-DSO DuckDB host casts (`duckdb_host_cast.hpp` for `EXTENSION_STATIC_BUILD=ON`)
  -> extension/src/plan/       [OWNER:PLAN_ADMIT]      Capability admission & pure Physical IR (`GpuSchedulerRouteKind`)
  -> extension/src/optimizer/  [OWNER:OPTIMIZER_ROUTE] Static route, cost, conservative AOT, `gpu_scheduler_eligibility.*` (`DS=0`/`DS=1` symmetric + `skip_gpu_over_vram` suppression)
  -> extension/src/planner/    [OWNER:PLANNER_LOWER]   One-time `PhysicalExprPlan`, `GpuPipelineGraph`, & stateless `gpu_scheduler_lowerer.*`
  -> extension/src/executor/   [OWNER:EXECUTOR_EXEC]   Dual-Scheduler (`CpuScheduler` + `gpu_scheduler_adapter.*`) + AQE + 3-Facet Operators + ExprOp Table
       |-> aqe_runtime.*       [OWNER:AQE_RUNTIME]     ONLY runtime adaptive & dual-scheduler decision maker (`SelectActiveScheduler`)
       |-> abi/                Central engine loader (`engine_loader.{hpp,cpp}`), 199-symbol static table (`embedded_symbol_table.cpp`), & verified auto-fetcher (`engine_installer.{hpp,cpp}`) over 12 headers / 27 ColumnStore slots
       `-> storage/            [OWNER:STORAGE_IO]      .tzdb vNext (`tzdb_subpage.*` 16-way Sub-Page index) / DuckDB / Parquet / Vortex adapters
```

- **Hard Include Rules**: `common/` and `compat/` have 0 upward includes (`compat/duckdb_host_cast.hpp` has zero includes from `plan/`, `optimizer/`, `planner/`, `executor/`, `storage/`, `abi/`). `plan/` never includes `optimizer/`, `planner/`, or `executor/`. Neither `plan/`, `optimizer/`, nor `planner/` ever includes `executor/`. `executor/` NEVER includes `optimizer/`.
- **Compiler Standard & Dual DuckDB Build**: Source remains strictly `-std=c++11` clean; `extension/CMakeLists.txt` compiles with C++11 on DuckDB `v1.3.0` and C++17+ (`TENZZA_DUCKDB_EXTENSION_LOADER_API`) on DuckDB `v2.0.1`+ via root `extension_config.cmake` (`TENZZA_BUILD_TESTS` defaults `OFF` in CMake, `ON` in `extension/Makefile`), `EXTENSION_STATIC_BUILD=ON` Linux default in `extension/Makefile`, `0` warnings on modified lines, **0 patches to `third_party/duckdb/`**.
- **LOC Budget (`SC-09`)**: `extension/src/executor/` recursive total `.cpp` + `.hpp` MUST remain **`<= 45,000` LOC** (combined 5-dir `common`+`plan`+`optimizer`+`planner`+`executor` **`<= 112,000` LOC**); every file `<= 2,500` LOC (soft target `<= 1,500`), pure LF (`0` CR).

---

## 2. Executor Minimalist Contract: Dual Scheduler + AQE + 3-Facet Operators

Inside `extension/src/executor/`, **nothing except clean scheduler dispatch, AQE, and 3-facet operators is permitted**:

1. **Dual-Scheduler Execution (`pipeline_executor.{hpp,cpp}` & `gpu_scheduler_adapter.{hpp,cpp}`)**:
   - **`CpuScheduler` (`pipeline_executor.{hpp,cpp}`)**: Drives `GpuPipelineGraph` stages and breakers over `PipelineStreamContext` (async stream ring; zero default-stream stalls), `PipelineBufferRegistry` (ref-counted VRAM buffers, multi-slot sync before free, 0-leak abort drain), cancellation, and breaker callbacks, with single-owner telemetry recording into `TenzzaClientContextState`.
   - **`GpuSchedulerAdapter` (`gpu_scheduler_adapter.{hpp,cpp}`, `[OWNER:EXECUTOR_EXEC]`)**: Thin deterministic C ABI bridge to the 7 `tenzza_gpu_scheduler_*` exports for `.tzdb` Scan+Agg, SIP Bloom Probe, and Spill Agg. Maintains a mutex-guarded idle handle pool (`<= 16` handles, `0` idle VRAM, per-query exclusive handle isolation for multi-threaded execution), delegates all AST/filter/chunk/SIP lowering to `extension/src/planner/gpu_scheduler_lowerer.{hpp,cpp}` (`[OWNER:PLANNER_LOWER]`) and `extension/src/storage/tzdb_subpage.{hpp,cpp}` (`[OWNER:STORAGE_IO]`), escalates `TENZZA_PRIM_ERR_OVERFLOW -> exec_spill_agg` when `supports_spill` is set, and pairs with bounded `ScopedGpuAdmission` slab-pool reservation + `query_id` wiring (`fragment_executor.cpp`) and `CheckSelectorVramPrecheckRecursive` bypass (`physical_gpu_fragment.cpp`).
2. **Runtime Adaptation & Scheduler Arbitration — AQE Only (`aqe_runtime.{hpp,cpp}`)**:
   - The **sole** runtime decision maker in `executor/` (including `AqeRuntimeDriver::SelectActiveScheduler` for the 3-way `auto` dual-scheduler precedence and Option Interaction Matrix).
   - Consumes **only measured runtime observations** (`TenzzaSchedulerPolicy`, stamped `GpuSchedulerRouteKind`, live `StoreRef` residency, exact `.tzdb` column bytes, `MemoryArbitrator` live headroom, measured post-filter row/byte counts, measured join build cardinality, SMEM/hash overflow signals).
   - Every transition MUST be authorized by `PhysicalNodePlan::aqe_fallback` (or the dual-scheduler Option Matrix) and emit an `AqeTriggerRecord` for `EXPLAIN ANALYZE` attribution (`[OWNER:AQE_RUNTIME]`).
3. **3-Facet Physical Operators & Table-Driven `ExprOp`**:
   - **Dataflow Facet**: every physical operator implements `GpuSource` (`Produce`), `GpuOperator` (`Process`), and/or `GpuSink` (`Consume` + `Finalize`), dispatched at pipeline/morsel granularity (zero per-row virtual dispatch). Whole-stage GPU fusion (`E5 JIT` / fused AOT) is exposed as a first-class `FusedStageOp`.
   - **Descriptor Facet**: every operator variant publishes a pure declarative `OperatorDescriptor` (supported shapes/encodings, `AotGateClass`, required `DataFeatureTrust`, cost/memory model hooks) read exclusively by `plan/` and `optimizer/`.
   - **Optional AQE Facet (`IAqeAdaptable`)**: implemented only by memory/skew-sensitive breakers (`HashAgg`, `Window`, `JoinProbe`, `SetOp`, `Sort/TopN`). Pure operators (`Filter`, `Projection`, `TinyAlu`) omit it and are structurally deterministic.
   - **Table-Driven `ExprOp`**: `planner/expr_compiler/physical_expr_planner.{hpp,cpp}` compiles every admitted expression once into `PhysicalExprPlan` (`extension/src/plan/expr_exec_plan.hpp`). `executor/` executes compiled ops via a flat `op_table[op.kind]` dispatch — **zero runtime AST matching**.

---

## 3. Non-Negotiable `extension/` Iron Laws (`SC-19a/b/c`)

1. **Zero `Try*` in `extension/src/executor/` (`SC-19a`)**:
   - **0** `Try[A-Z]*` function definitions or declarations and **0** `if (TryA) else if (TryB)` route-probing chains inside `extension/src/executor/`.
   - Operator dispatch is a single exhaustive switch/table lookup over the concrete strategy stamped by `optimizer/` + `planner/`. If a stamped plan violates a static precondition, fail fast with `[OWNER:PLANNER_LOWER]` or `[OWNER:PLAN_ADMIT]`.
2. **Zero Static Estimates in `extension/src/executor/` (`SC-19b`)**:
   - **0** references to `estimated_cardinality`, `has_estimated_cardinality`, `est_ndv`, `est_max_ndv`, or static `selectivity` inside `extension/src/executor/` (sole read-only exception: `extension/src/abi/explain_analyze.{hpp,cpp}`).
3. **Conservative Data-Feature AOT Gate in `optimizer/` (`SC-19c`)**:
   - Every AOT/fast-path MUST declare `AotGateClass::ShapeOrEncodingOnly` or `AotGateClass::DataFeatureDependent`.
   - `DataFeatureDependent` strategies MUST reject `DataFeatureTrust::UnverifiedEstimate` and activate ONLY on `HardDomainBound`, `StorageMetadataExact`, `BuildSideMeasured`, or zero-cliff bounded AQE; default conservatively to general cliff-free paths (`HashGroupedGlobal`/`Partitioned`, `HashJoinMaterialized`, `E3`/`E4`/`E5`).
4. **Bitmask, Pinning, Host-Scalar, & Metal Admission Safety**:
   - Every `StoreRef` consumer MUST hold `ScopedStoreRefPinGuard`.
   - Every overflow-checked expression/cast MUST intersect `input.filter_bitmask` so masked-out rows never throw spurious errors.
   - Zero unexpected `host_scalar_rows` (`TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR=1`); keep `levenshtein`/`editdist3` strictly `ALLOWED_MASKED_HOST`.
   - Any CUDA/ROCm-only capability not yet implemented in `engine/metal/` MUST be guarded with `#ifndef __APPLE__` in `extension/src/plan/gpu_capability_contract.hpp`.
5. **Dual-Scheduler Observability & `.tzdb` vNext Sub-Page Contracts**:
   - `tenzza_scheduler_stats()` (16 columns, `extension/src/tenzza_status.cpp`) MUST remain observer-safe, hook-exempt in BOTH `PlanContainsStatusFunction` and `PhysicalPlanContainsStatusFunction` (`tenzza_optimizer_hook.cpp`), and strictly **0 `dlopen`** before engine initialization (`IsGpuSchedulerAvailableNow()`), leaving 26-column `tenzza_status()` untouched.
   - `ClassifyGpuSchedulerEligibility` (`extension/src/optimizer/physical/gpu_scheduler_eligibility.{hpp,cpp}`) MUST classify identically under `DS=0` (`Tier2Spec`) and `DS=1` (`Tier1Base`), and `physical_plan_selector.cpp` suppresses `skip_gpu_over_vram` on `GpuScheduler`-routed nodes only when `ResolveTenzzaSchedulerPolicy != CPU`.
   - `.tzdb` vNext Sub-Page metadata (`extension/src/storage/tzdb_subpage.{hpp,cpp}`) uses `TZDB_FOOTER_FLAG_SUBPAGE_INDEX = 16u` at footer tail #7, enforces the per-RG `<= +2%` size-inflation gate across all 6 `TzdbSubPageLayoutKind`s (`0..5`), exposes column 8 `has_subpage_index` in `tenzza_tzdb_info()`, and preserves legacy flags across `tenzza_append_tzdb` and `PinDeltaView()`.
6. **Program C ABI Loader, Auto-Fetcher, Cross-DSO Casts, & Packaging Contracts**:
   - **Central ABI Engine Loader (`extension/src/abi/engine_loader.{hpp,cpp}`)**: sole owner of `libtenzza_engine.{so,dylib}` handle lifecycle (`ResolveEngineSymbol`, `ResolveEngineSymbolIfLoaded`, `ResetFailedEngineLoaders`, never `dlclose()` an active CUDA/HIP handle) — **zero** ad-hoc engine `dlopen`/`dlsym`/`RTLD_DEFAULT` elsewhere in `extension/src/`.
   - **199-Symbol Static Embedded Table (`extension/src/abi/embedded_symbol_table.cpp`)**: ASCII-sorted binary-search table covering all 199 frozen C ABI exports (`LookupEmbeddedEngineSymbol`, cold-safe `LookupEmbeddedEngineSymbolColdSafe`) for `TENZZA_EMBED_ENGINE=ON` builds linking `libtenzza_engine_static.a`.
   - **Verified Engine Auto-Fetcher & Observer Safety (`extension/src/abi/engine_installer.{hpp,cpp}`)**: `LOAD tenzza;` defaults `tenzza_execution_mode = 'auto'` and `tenzza_auto_download = true` (`TENZZA_OFFLINE=1` disables) with zero eager GPU init until the first eligible analytical query (`PlanHasGpuEligibleCandidate`). `tenzza_engine_info()` (10 cols, 0 `dlopen`) and `CALL tenzza_install_engine(...)` (5 cols) are hook-exempt in both `PlanContainsStatusFunction` and `PhysicalPlanContainsStatusFunction`; remote downloads probe GPU hardware first and verify SHA-256 + RSA-2048 over `.gz` bytes before decompression or `dlopen()`.
   - **RTTI-Free Cross-DSO Host Casts (`extension/src/compat/duckdb_host_cast.hpp`)**: under `EXTENSION_STATIC_BUILD=ON` (`-fvisibility=hidden -Wl,--exclude-libs,ALL`), never use cross-DSO `dynamic_cast` / `DynamicCastCheck` on DuckDB host types (`DuckTableEntry`, `DuckCatalog`, `DuckTransactionManager`, `TableScanBindData`, `MultiFileBindData`, `ParquetReader`); always use `compat/duckdb_host_cast.hpp`.
   - **Packaging & Publishing Verification**: validate split or embedded artifacts with `scripts/build/verify_packaging.py --mode split|embedded` (and `--max-glibc 2.28 --max-glibcxx 3.4.25` in `docker/Dockerfile.manylinux_2_28`), and sign/publish custom repos via `scripts/build/sign_and_publish_repo.py`.

---

## 4. Adding a New Operator or Expression Checklist

1. Declare capability & backend support in `extension/src/plan/gpu_capability_contract.hpp` (`#ifndef __APPLE__` if Metal deferred) and IR spec in `exec_ir.hpp` / `expr_exec_plan.hpp`.
2. Register `AotGateClass`, `DataFeatureTrust`, and cost/memory model in `extension/src/optimizer/physical/`.
3. Lower AST & pre-extract all literal/regex/cast metadata once in `extension/src/planner/`.
4. Implement the deterministic Facet or `ExprOp` handler in `extension/src/executor/` (0 `Try*`, 0 static estimates; attach `IAqeAdaptable` only if live VRAM/skew adaptation is required).
5. Add unit + differential tests and verify:
   ```bash
   make build && rm -f extension/build/libtenzza_engine.so extension/build/release/extension/tenzza/libtenzza_engine.so
   make lint REQUIRE_CODEGEN=0
   flock /tmp/tenzza_gpu_test.lock ctest --test-dir extension/build/release/extension/tenzza --output-on-failure
   flock /tmp/tenzza_gpu_test.lock PYTHONPATH=python:. .venv/bin/python -m pytest -q \
     tests/test_arch_runtime_invariants.py tests/test_shape_first_aqe_no_cliff.py \
     tests/test_gpu_scheduler_contract.py tests/test_gpu_scheduler_e2e.py \
     tests/test_gpu_scheduler_diff_corpus.py tests/test_tzdb_subpage_format.py \
     verification/variants/test_dispatch_cliffs.py verification/generalization/test_antihack_metamorphic_and_host_leak.py \
     tests/test_poison_corpus_differential_fuzzer.py
   ```
