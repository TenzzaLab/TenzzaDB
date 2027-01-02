# Architecture

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg">
  <img alt="TenzzaDB execution pipeline inside DuckDB" src="assets/architecture-light.svg" width="860">
</picture>
</div>

**TenzzaDB** is a general-purpose, in-process single-GPU analytical SQL engine built as a native **DuckDB `v1.3.0` / `v2.0.1`** extension (`tenzza.duckdb_extension`) paired with a pure-native C++20 / CUDA / AMD ROCm HIP / Apple Silicon Metal 4 compute engine (`libtenzza_engine.so` on Linux, `libtenzza_engine.dylib` on macOS — or statically embedded via `TENZZA_EMBED_ENGINE=ON` — zero third-party tensor runtime dependencies / zero runtime Python / zero TVM).

TenzzaDB v2 is structured around five engineering moats:
1. **In-Process DuckDB Extension (7-Directory Acyclic Architecture)**: Runs inside standard `duckdb.connect()` sessions (`tenzza.enable()`) while reusing DuckDB 1.3.0's full native protocol and client ecosystem (`.arrow()`, Polars, ADBC, CLI, Parquet, Vortex, Iceberg) without patching `third_party/duckdb/`.
2. **Compute Directly on Compressed Data**: Transfers compact encoded columns (`Constant`, `RLE`, `BitPacking`, `FSST`, `LocalDict`, `TransientDict`, `.tzdb` `TZDB0001` vNext with 16-way Sub-Page indexing) over PCIe and executes filters, transforms, and aggregations directly on compressed/dictionary representations, emitting capped DuckDB `DictionaryVector`s (`<= 65,536` entries / `<= 4 MiB`) directly from GPU output.
3. **Tri-Platform Pure Native C++20 Runtime**: Compiles one unified codebase across NVIDIA CUDA (`sm_75`–`sm_90`), AMD ROCm HIP (`gfx90a`/`gfx942`/`gfx1100`), and Apple Silicon Metal 4 / UMA behind **12 pure-C11 ABI headers** (`engine/include/tenzza_*.h`, exact 27-slot `TenzzaColumnStoreAPI`, **199** exported `tenzza_*` symbols including the 8 `tenzza_gpu_scheduler_*` exports, `tenzza_device_wrap_host_uma`, Stream-While-Populate RG ingest, and additive StageIR SQL fusion entrypoints) and a shared pure-host `engine/common/` semantics layer (`c++ -std=c++20 -Wall -Wextra -Werror`).
4. **Shape-First Cost-Driven AOT + Dual-Scheduler (`CpuScheduler` / `GpuScheduler`) + AQE Feedback + 4-Tier Performance Architecture**: Pairs universal Tier-1 general operators (zero performance cliffs) with Shape-First AOT specializations, `ColumnStatsProvider` + 6 O(N) Cost Selectors (`< 300 us` median planning latency), `RuntimeStatsCache` AQE feedback, a GPU-driven Wave-Sliced Persistent Worker (`GpuScheduler`) for cold/out-of-core `.tzdb` workloads, offline TileLang AOT, and pure-C++ async NVRTC/HIPRTC JIT.
5. **Permanent Static & Runtime Architectural Invariant Gates**: Enforces all v2 architectural contracts (`SC-01..SC-19d`) continuously via pure-CPU `tests/test_arch_invariants.py` (`< 2.0s` in `make lint`), GPU `tests/test_arch_runtime_invariants.py` (in `make verify-quick`), and the 7-pillar `verification/` platform.

For the 1-to-1 reference of all 12 pure-C11 ABI headers, 5 active TileLang kernels, compressed encodings, and `tenzza_status()` telemetry, see [Operator Support Matrix](operator-support-matrix.md). For the M1–M7 & post-M7 M8 Apple Silicon roadmap, see [Roadmap](roadmap.md).

---

## High-Level Execution Flow

```mermaid
flowchart TD
    SQL["Standard SQL (tenzza.enable() / tenzza sql CLI / minimal tenzza_server)"]
    DUCK_FE["DuckDB 1.3.0 Frontend (Parser, Binder, Catalog, Logical Optimizer)"]
    HOOK["Optimizer Hook & Prepared Policy Guard (tenzza_optimizer_hook.cpp)"]
    LOG_OPT["extension/src/optimizer/logical/: LogicalPassManager (10 Rules) + VerifyLogicalPlanInvariants"]
    PLANNER["extension/src/planner/: GpuAdmission + FragmentPushdown + ExprCompiler + PipelineBuilder + GpuSchedulerLowerer"]
    PHYS_OPT["extension/src/optimizer/physical/ & cost/: ColumnStatsProvider + 6 O(N) Cost Selectors (<300us) + 3 Physical Rules + GpuSchedulerEligibility + RuntimeStatsCache AQE"]
    DECISION{"GPU Native Lowering & VRAM Pre-Check (<500us)?"}
    FALLBACK["DuckDB 1.3.0 CPU Plan (selected_engine: duckdb, kernel_tier: duckdb_fallback)"]
    EXEC["extension/src/executor/: AqeRuntimeDriver::SelectActiveScheduler -> CpuScheduler (GpuPipelineExecutor + GpuMorsel) OR GpuSchedulerAdapter (Pooled C ABI Bridge)"]
    GPUSCHED["engine/pipeline/gpu_scheduler/ & engine/metal/metal_gpu_scheduler.mm: Wave-Sliced Persistent Worker, 64B Mapped SQ/CQ Ring, Coalescing Host Proxy (io_uring/pread/GDS/Metal UMA)"]
    STORAGE["extension/src/storage/: MVCC-Gated DuckDB Adapter, .tzdb TZDB0001 vNext (16-Way Sub-Page Index), Parquet GPU Page Decoder, Vortex, Iceberg"]
    ENGINE_COMMON["engine/common/ (Pure-Host C++20 -Werror Single-Source Semantics: DuckDB Float/NULL, VNativeDictView, TZDB, Regex NFA IR, Unicode LUT)"]
    T1["Tier 1 — Universal General GPU Operators (CUB/rocPRIM/Metal Primitives, 87/87 Expr VM E3/E4, Hash/Radix/Sort/Window/SetOp)"]
    T2["Tier 2 — Shape-First AOT & Compressed-Domain Specializations (TinyAlu E0, Domain Lift E1, TransientDict, L2Radix, ZeroMat, SWAR Strings)"]
    T3["Tier 3 — Offline Build-Time AOT (engine/tilelang/: 5 Active PrimFuncs + Vector PrimFuncs -> generated_kernels.{hpp,cu,hip})"]
    T4["Tier 4 — Runtime Pure-C++ Async JIT (engine/expr/jit_codegen/, dlopen libnvrtc/libhiprtc, 0 ms cold fallback, literal-free IR)"]
    OUT["Pinned D2H + Capped DictionaryVector Emit + 26-Col tenzza_status() + 9-Col tenzza_storage_stats() + 16-Col tenzza_scheduler_stats() + White-Box EXPLAIN / tenzza_last_profile_json()"]

    SQL --> DUCK_FE
    DUCK_FE --> HOOK
    HOOK --> LOG_OPT
    LOG_OPT --> PLANNER
    PLANNER --> PHYS_OPT
    PHYS_OPT --> DECISION
    DECISION -->|"mode=duckdb, unsupported, or VRAM pre-check skip under mode=auto"| FALLBACK
    DECISION -->|"Supported (or fail closed under mode=gpu / tenzza_required=true)"| EXEC
    EXEC --> GPUSCHED
    EXEC --> STORAGE
    GPUSCHED --> STORAGE
    EXEC --> ENGINE_COMMON
    GPUSCHED --> ENGINE_COMMON
    STORAGE --> T1
    STORAGE --> T2
    STORAGE --> T3
    STORAGE --> T4
    FALLBACK --> OUT
    GPUSCHED --> OUT
    T1 --> OUT
    T2 --> OUT
    T3 --> OUT
    T4 --> OUT
```

---

## Core Architectural Pillars

### 1. Seven-Directory Acyclic `extension/src/` Architecture (`SC-07`, `SC-08`, `SC-09`, `SC-12`)

The strict `-std=c++11` DuckDB 1.3.0 extension is decomposed into **7 acyclic layers** with hard static include-DAG, containment, and LOC gates enforced in `make lint`:

1. **`extension/src/common/` (Pure Leaf — 0 upward includes)**:
   - Single-point `ExecutionTier` (`Tier1Base` vs `Tier2Spec`) resolution and `TenzzaSchedulerPolicy` (`AUTO` / `CPU` / `GPU`) + `TENZZA_SCHEDULER` env parsing with `SettingScope::LOCAL` precedence (`config_flags.hpp`), canonical optimizer rule disable-list parsing (`tenzza_disable_rule`), `tenzza_verify_plan_invariants`, typed `GpuVramBudgetExceeded` & cancellation helpers (`error_and_cancel.hpp`), and white-box `PlanningTelemetry` / `GpuProfileSnapshot` structs (`telemetry_and_profile.hpp`).
2. **`extension/src/plan/` (Pure Plan IR & Contracts — literal 0 includes of `executor/`, `optimizer/`, `planner/`)**:
   - `exec_ir.hpp` & `pipeline_ir.hpp` (`[OWNER:PLAN_ADMIT]`, including `GpuSchedulerRouteKind` (`CpuOnly`, `GpuScanAgg`, `GpuSipProbe`, `GpuSpillAgg`), `gpu_sched_route`, `gpu_sched_supports_spill`, `gpu_sched_ineligible_reason`, and `FormatLogicalFragmentExplainParams`), `gpu_capability_contract.hpp` (`NATIVE_GPU` vs `ALLOWED_MASKED_HOST`), `memory_bounded_policy.hpp`, canonical function-alias routing (`func_alias_canonical.hpp` — `SC-08`), `plan_json_serializer.*`, and `profile_formatter.*`.
3. **`extension/src/optimizer/{logical,physical,cost}/` (Rule-Driven + O(N) Cost-Driven Optimizer — `SC-05`, `SC-17`)**:
   - **`logical/`**: `LogicalPassManager` running 10 toggleable logical rewrite rules (`CanonicalizeFuncAliases`, `ExpandScalarMacros`, `StripCompressShells`, `FoldSmallChunkGetToIn`, `InlineLogicalCse`, `CollapseTrivialProjections`, `FilterProvenance`, `LeftJoinIsNullToAnti`, `PushJoinBelowOuterJoin`, `FunctionalDependencyStrip`) with optional release-active `VerifyLogicalPlanInvariants` after every rule (`SET tenzza_verify_plan_invariants = true`).
   - **`cost/`**: `ColumnStatsProvider` + `GpuHardwareCostProfile` combining DuckDB catalog/zone-map metadata with `RuntimeStatsCache` measured actuals in O(N) time (`< 300 us` median `planning_us`).
   - **`physical/`**: `PhysicalPassManager` (3 toggleable physical rules: `DagCteAndRollupShare`, `DictPropagation`, `SubtreeMultiAggRecognize`), **6 O(N) Cost Selectors** (`agg_and_fusion_selectors.cpp`, `join_cost_selectors.cpp`, `exec_tier_and_morsel_selectors.cpp`) separating **Shape/Encoding Policy** from **Distribution Policy**, and static deterministic **`gpu_scheduler_eligibility.{hpp,cpp}`** (`[OWNER:OPTIMIZER_ROUTE]`, `DS=0`/`DS=1`-symmetric classification + `skip_gpu_over_vram` suppression in `physical_plan_selector.cpp` when `ResolveTenzzaSchedulerPolicy != CPU`), emitting white-box `EXPLAIN` cost breakdowns (`shape_encoding_policy`, `distribution_policy`, `unified_cost_selected_ms`, `unified_cost_alt_ms`, `unified_cost_alt_strategy`).
   - Every rule can be bisected via `SET tenzza_disable_rule = '<RuleName>'` (validated against the 13 canonical rules; invalid names raise `InvalidInputException`) with automatic prepared-statement rebind (`GuardPreparedPolicy`).
4. **`extension/src/planner/`**:
   - `GpuAdmission` (`admission/`), `FragmentIR` & `FragmentPushdown`, `ExprCompiler` & `ExprProgramLowerer`, `KernelRegistry` (1:M) & `KernelSelector` (with fail-closed `INELIGIBLE_FORCED_VARIANT` enforcement — `SC-06`), `PipelineBuilder`, `GpuPostOptimizer`, and pure stateless **`gpu_scheduler_lowerer.{hpp,cpp}`** (`[OWNER:PLANNER_LOWER]`, lowering `.tzdb` AST/filters/chunks/aggregates/SIP joins into pure-C11 descriptors and DuckDB result collections).
5. **`extension/src/executor/` (0 includes of `optimizer/`; 0 non-executor includes of `executor/`; `<= 45,000` LOC)**:
   - Push-based **`GpuPipelineExecutor`** (`pipeline_executor.*`, `CpuScheduler`) executing **`GpuMorsel`** (`abi/gpu_morsel.hpp`) batches across modular **`operators/`** (`scan_source`, `fused_stage_op`, `agg_sink`, `join_sink_probe`, `window_sort_setop_sink`, `cte_delim_sink`) with 0 default-stream-0 syncs and 0 `thread_local` mutable statics (`SC-18c`).
   - **`AqeRuntimeDriver`** (`aqe_runtime.{hpp,cpp}`, `[OWNER:AQE_RUNTIME]`): sole runtime scheduler selector (`SelectActiveScheduler` implementing 3-way `auto` precedence and the Option Interaction Matrix from live measured facts only — zero `SC-19a` `Try*` and zero `SC-19b` static estimate reads), plus breaker-localized `AqeReplanHook` and RowGroup-aligned `AqeOverflowRetry`.
   - **`GpuSchedulerAdapter`** (`gpu_scheduler_adapter.{hpp,cpp}`, `[OWNER:EXECUTOR_EXEC]`): thin pooled-handle C ABI bridge (`0` idle VRAM, mutex-guarded per-query handle isolation up to 16 idle handles, `TENZZA_PRIM_ERR_OVERFLOW -> exec_spill_agg` runtime escalation, bounded `ScopedGpuAdmission` slab-pool request and `query_id` propagation in `fragment_executor.cpp`, and defense-in-depth `CheckSelectorVramPrecheckRecursive` bypass in `physical_gpu_fragment.cpp`).
   - Zero-allocation `< 500 us` VRAM pre-check for giant indivisible breakers, typed `GpuVramBudgetExceeded` (0-leak CPU fallback in `auto` mode; clear `OutOfMemoryException` + clean recovery in strict `gpu` mode), and capped direct DuckDB `DictionaryVector` emission (`abi/result_emit.{hpp,cpp}`, `<= 65,536` entries and `<= 4 MiB`, falling back cleanly to flat vectors when over cap).
6. **`extension/src/storage/` (`[OWNER:STORAGE_IO]`)**:
   - MVCC-gated DuckDB 1.3.0 segment adapter (`CheckTableMvccForResidentCache`: `CLEAN_COMMITTED` -> `RESIDENT_STORE`, dirty/uncommitted transactions -> `DUCKDB_MVCC_STREAM`), immutable & delta `.tzdb` (`TZDB0001` vNext with `tzdb_subpage.{hpp,cpp}` 16-way Sub-Page indexing, per-RG `<= +2%` size-inflation gate, and legacy O(1) span resolver), Parquet direct GPU page decoder, Vortex direct adapter, and Apache Iceberg table function.
7. **`extension/src/abi/` & `extension/src/compat/`**:
   - Central ABI engine loader (`engine_loader.{hpp,cpp}` — sole owner of `libtenzza_engine.{so,dylib}` handle lifecycle, zero ad-hoc engine `dlopen`/`dlsym`/`RTLD_DEFAULT`), exact 199-symbol compile-time static table (`embedded_symbol_table.cpp`), verified engine auto-fetcher (`engine_installer.{hpp,cpp}`), domain loaders (`primitives_loader` [including the 7 `tenzza_gpu_scheduler_*` symbols and lock-free `IsGpuSchedulerAvailableNow()` probe], `string_expr_loader`, `lakehouse_gpu_loader`, `m6_longtail_loader`, `ops_dispatch`), morsel/emit bridges (`gpu_morsel.hpp`, `result_emit.{hpp,cpp}`), column/nested upload-download bridges, and pure-leaf RTTI-free cross-DSO host casts (`compat/duckdb_host_cast.hpp` for `EXTENSION_STATIC_BUILD=ON`).

### 1.1 Dual-Scheduler Architecture (`CpuScheduler` vs `GpuScheduler`) & `.tzdb` vNext Sub-Page Format

TenzzaDB pairs its resident-cache **`CpuScheduler`** (`GpuPipelineExecutor` + `GpuColumnStore`) with a GPU-driven **`GpuScheduler`** (`engine/pipeline/gpu_scheduler/` & `engine/metal/metal_gpu_scheduler.mm`) designed for cold, selective, and out-of-core `.tzdb` analytical scans, SIP Bloom joins, and tight-VRAM high-NDV spill aggregations:

- **Six-Layer Dual-Scheduler Split**:
  - `extension/src/common/config_flags.hpp`: `TenzzaSchedulerPolicy` (`AUTO`, `CPU`, `GPU`) and `TENZZA_SCHEDULER` env parsing with `SettingScope::LOCAL` precedence.
  - `extension/src/plan/{exec_ir.hpp,pipeline_ir.hpp}` (`[OWNER:PLAN_ADMIT]`): `GpuSchedulerRouteKind` (`CpuOnly`, `GpuScanAgg`, `GpuSipProbe`, `GpuSpillAgg`) + `gpu_sched_supports_spill` + `gpu_sched_ineligible_reason`.
  - `extension/src/optimizer/physical/gpu_scheduler_eligibility.{hpp,cpp}` (`[OWNER:OPTIMIZER_ROUTE]`): static `DS=0`/`DS=1`-symmetric eligibility classifier (`ClassifyGpuSchedulerEligibility`) + `skip_gpu_over_vram` suppression in `physical_plan_selector.cpp` when `policy != CPU`.
  - `extension/src/planner/gpu_scheduler_lowerer.{hpp,cpp}` (`[OWNER:PLANNER_LOWER]`): pure stateless AST/filter/chunk/agg/join descriptor lowerer and DuckDB result emitter.
  - `extension/src/executor/aqe_runtime.{hpp,cpp}` (`[OWNER:AQE_RUNTIME]`): sole runtime scheduler selector (`SelectActiveScheduler`) enforcing exact 3-way `auto` precedence (small cold `.tzdb` without loaded `.so` -> `LogicalTzdbCpuSource`; hot-resident or fits-in-headroom `.tzdb` -> `CpuScheduler` + `GpuColumnStore`; cold OOC `cold_col_bytes > live_store_headroom_bytes` or tight-VRAM spill -> `GpuScheduler`) and the full Option Interaction Matrix.
  - `extension/src/executor/gpu_scheduler_adapter.{hpp,cpp}` (`[OWNER:EXECUTOR_EXEC]`): thin pooled-handle C ABI adapter (`0` idle VRAM, per-query handle isolation, `TENZZA_PRIM_ERR_OVERFLOW -> exec_spill_agg` escalation).
- **Engine Wave-Sliced Persistent Worker (`engine/pipeline/gpu_scheduler/` & `engine/metal/metal_gpu_scheduler.mm`, `[OWNER:ENGINE_KERNEL]`)**:
  - **Mapped SQ/CQ Ring (`ring_protocol.hpp`)**: 64-byte cacheline-aligned `GpuIoSqEntry`, 32-byte `GpuIoCqEntry`, 64-byte `MappedRingHeader`, and `DeviceChunkTable` slots (`DeviceRgSlot`, `DeviceSubPageSlot`, `DeviceRingQueue`), synchronized across PCIe/UMA via portable system-scope atomics in `engine/runtime/gpu_compat.hpp`.
  - **Coalescing Host Proxy (`host_io_proxy.{hpp,hip}`)**: Plugs into Linux raw `io_uring` (`O_DIRECT` with seamless `EINVAL` buffered retry), bounded `pread` fallback, optional `dlopen` cuFile GDS, or Apple Silicon Metal UMA (`MTLResourceStorageModeShared` + mandatory `m8::flush()` fence in `engine/metal/metal_gpu_scheduler.mm`). Merges adjacent sub-page reads (`<= 4 KiB` gap, up to `2 MiB` span), transfers asynchronously over dedicated `s_dma`, backs `OP_SPILL_SLAB`/`OP_UNSPILL_SLAB` via Tier-1 pinned host / Tier-2 NVMe temp files, and propagates any I/O failure or cancellation via mapped `host_abort_flag` so active GPU waves exit cleanly in `< 1 ms` with zero TDR hangs.
  - **Time-Sliced Wave Execution (`wave_worker.hip`, `subpage_decode.hpp`, `scan_agg_wave.hip`, `sip_probe_wave.hip`, `spill_agg_wave.hip`)**: Runs `1–10 ms` per wave (default `3 ms`), allocates **0 bytes of idle GPU VRAM** at `tenzza_gpu_scheduler_create`, leases strictly bounded transient `DeviceChunkTable` slabs from `MemoryArbitrator` via `StreamScopedDeviceBuf` (`query_live_bytes == 0` post-query), and decodes 12 standalone `.tzdb` inner codecs across all 6 `TzdbSubPageLayoutKind`s (`0..5`).
- **Additive `.tzdb` vNext Sub-Page Wire Format (`engine/include/tenzza_tzdb_format.h` & `extension/src/storage/tzdb_subpage.{hpp,cpp}`)**:
  - Allocates non-colliding `TZDB_FOOTER_FLAG_SUBPAGE_INDEX = 16u` (`1u << 4`; canonical column-indexed footer tail position #7 immediately after optional `TzdbColSkipIndexEntry[num_cols]`), `TZDB_SUBPAGE_ROWS = 7680u`, `TZDB_SUBPAGES_PER_RG = 16u`, 32-byte `TzdbSubPageColDirEntry`, and 96-byte `TzdbRgSubPageEntry`.
  - Defines 6 `TzdbSubPageLayoutKind`s (`0..5`): `TZDB_SP_LAYOUT_WHOLE_RG (0)`, `TZDB_SP_LAYOUT_CONTIGUOUS_INNER (1)`, `TZDB_SP_LAYOUT_ALIGNED_OUTER_BLOCKS (2)`, `TZDB_SP_LAYOUT_PLANAR_INNER (3)`, `TZDB_SP_LAYOUT_ALIGNED_OUTER_PLANAR (4)`, and `TZDB_SP_LAYOUT_VARCHAR_RAW_SPLIT (5)`, preserving 100% byte-identical standard uncompressed inner payloads, substream skip boundaries, and a per-RG `<= +2%` size-inflation gate. Legacy v1/v2 `.tzdb` files remain 100% backward-compatible via O(1) span resolution (`ResolveLegacyTzdbSubPageEntry`).

### 2. Four-Tier Synergistic Performance Architecture (90/5/5 Rule)

All GPU compute compiles into a single self-contained native library (`libtenzza_engine.so` on Linux, `libtenzza_engine.dylib` on macOS) linking only `cudart` (CUDA), `hip::host` (ROCm), or Apple Metal frameworks plus standard system libraries:

- **Tier 1 — High-Performance General Operators (Universal Floor, Zero Cliffs)**:
  - Branch-free CUB/rocPRIM/Metal tensor primitives (`engine/runtime/primitives_*.hip`), micro-tiled bytecode expression VM (`E3`/`E4`), general open-addressing and radix-partitioned GroupBy (`A4`–`A6`), chained & partitioned multi-key Hash Joins (`J2`/`J3`/`J5`/`J6`), unbounded multi-key mixed-type GPU Sort, native SQL Window (`RANGE`/`GROUPS`/`EXCLUDE`/`IGNORE NULLS`/`FILTER`), and Set Operations (`UNION`/`INTERSECT`/`EXCEPT`).
  - Under `TENZZA_DISABLE_SPECIALIZATIONS=1` / `SET tenzza_disable_specializations = true` (`ExecutionTier::Tier1Base`), always-on compressed scans, memory-bounded chunking, and Tier-1 general operators execute with **0 JIT**, **0 evictions**, **0 unexpected host-scalar rows**, and **0 CPU fallbacks** (`SC-07`).
- **Tier 2 — Shape-First AOT & Compressed-Domain Specializations (`ExecutionTier::Tier2Spec`)**:
  - Operates directly on VRAM-resident compressed layouts (`FIXED_COMP`, `VARCHAR_NATIVE_COMP`, `LocalDict`, `FSST`, and `VARCHAR_DICT_TRANSIENT` zero-copy `d_row_codes` + `is_canonical` `u32` fast paths) with `< 1 ms` ZoneMap RowGroup pruning and `FixedComp` `SegmentCursor`.
  - Planner-selected AOT fusion (`TinyAlu`, `DECIMAL64/128` magic div/mod, 15-byte inline `ShortStrKey128`, 32-bit packed narrow keys, Star-Join `Chained Probe -> ZeroMat`, single-pass `L2Radix` + bitmask distinct, `sort.tiny_alu_topn`) gated by Shape-vs-Distribution cost selectors and `RuntimeStatsCache` AQE feedback to enforce **No-Cliff (`DS=0 <= 1.15 * DS=1`)** across tiny/medium/high NDV, heavy Zipf skew, and extreme filter selectivities.
- **Tier 3 — Offline Build-Time AOT Codegen (TileLang, ~5%)**:
  - `engine/tilelang/fused_ops.py` holds the **5 active PrimFuncs** (`tl_expr_cond_affine_f64`, `tl_expr_date_trunc_min_i64`, `tl_expr_decimal_revenue_i64`, `tl_res_dense_count_i8`, `tl_string_hash_batch`) alongside `engine/tilelang/vector_ops.py` for sharded vector distance / IVF-PQ ANN, lowered offline via `engine/tilelang/generate_kernels.py` into pure C++/CUDA/HIP (`engine/tilelang/generated_kernels.{hpp,cu,hip}` guarded by `#ifdef TENZZA_GPU_BACKEND_ROCM`).
  - Zero Python, TVM, or TileLang runtime dependency in C++; verified byte-exact by `scripts/ci/check_tilelang_codegen.py --verify-codegen`.
- **Tier 4 — Runtime Pure-C++ Online Async JIT (~5%)**:
  - `engine/expr/jit_codegen/` (`dlopen` `libnvrtc.so` / `libhiprtc.so` — zero hard link dependency, zero Python/TVM) for deeply nested expressions and multi-op chains.
  - Cold misses execute immediately at 0 ms via Tier 1/2 while a background C++ thread compiles into a bounded LRU cache keyed strictly by a **literal-free, table/column-name-free structural signature** (strictly disabled under `Tier1Base`).

### 3. Tri-Platform Pure-Host `engine/common/` & 12 Pure-C11 ABI Headers (`SC-01`, `SC-04`, `SC-12`)

- **Shared Pure-Host `engine/common/` (`c++ -std=c++20 -Wall -Wextra -Werror`)**:
  - Single-source header-only semantics shared cleanly across NVIDIA CUDA, AMD ROCm HIP, and Apple Silicon Metal 4 (`engine/metal/`): DuckDB float/`-0.0`/NULL canonicalization (`semantics/duckdb_semantics.hpp`), IANA TZDB RFC 8536 parser & zone table (`semantics/tzdb_zone_table.hpp`), `VNativeDictView` compressed VARCHAR reader (`storage_views/vn_dict_view.hpp`), Thompson NFA regex IR (`text_and_format/regex_nfa_ir.hpp`), Unicode case/strip LUT (`text_and_format/unicode_case_strip_lut.hpp`), and printf/cast rules (`text_and_format/printf_and_cast_rules.hpp`).
  - Static CI checks guarantee 0 CUDA/HIP/Metal includes, 0 `__syncthreads`/`__global__` tokens, `<= 1,500` LOC per file, and single-TU pure-host C++20 `-Werror` compilation.
- **Exactly 12 Pure-C11 ABI Headers (`engine/include/tenzza_*.h`)**:
  - Zero vendor CUDA/HIP/CUB/rocPRIM/DuckDB C++ types (`typedef void *TenzzaStream;`), `TENZZA_BACKEND_METAL = 3`, `uint8_t unified_memory` for UMA zero-copy buffers, exact **27-slot `TenzzaColumnStoreAPI`** (0 operator slots), and exact **199 exported `tenzza_*` symbols** (including the 8 `tenzza_gpu_scheduler_*` exports, `tenzza_device_wrap_host_uma`, 3 Stream-While-Populate RG ingest exports, and 3 StageIR SQL fusion exports):
  1. `tenzza_version.h` — ABI version, `TenzzaStatus`, `TenzzaBackendKind` (`CUDA=1`, `ROCM=2`, `METAL=3`), `TenzzaDeviceInfo`, `tenzza_device_{count,available,info}`, `tenzza_warmup_runtime`
  2. `tenzza_types.h` — `TenzzaStream`, `TenzzaDType`, `TenzzaColumnStorageKind`, 160-byte `TenzzaColumnView`, `TenzzaTableDesc`, `TenzzaI128`, unified `TenzzaPredOp`
  3. `tenzza_tzdb_format.h` — Byte-exact `.tzdb` (`TZDB0001`/`TZMB`/`TZFT`) wire format + additive vNext Sub-Page flags/structs (`TZDB_FOOTER_FLAG_SUBPAGE_INDEX = 16u`, 6 `TzdbSubPageLayoutKind`s `0..5`, 32B `TzdbSubPageColDirEntry`, 96B `TzdbRgSubPageEntry`)
  4. `tenzza_primitives_api.h` — 17 tensor primitives (`tenzza_prim_*`), device/pool memory ops (incl. `tenzza_device_wrap_host_uma`), base128 leases, `MemoryArbitrator` & `HostSpillManager`, `GpuProfiler`, `CancellationToken`, `GpuAdmissionGate`, `MorselPipeline`, and the 8 `tenzza_gpu_scheduler_*` GPU-Based Scheduler exports (`probe`, `create`, `destroy`, `exec_scan_agg`, `exec_sip_probe`, `exec_spill_agg`, `exec_stage`, `stats`)
  5. `tenzza_storage_api.h` — Pure Storage/Cache/Codec vtable ONLY (0 operator slots; exact 27-slot `TenzzaColumnStoreAPI`), GPU/CPU block & TZDB codecs, plus standalone Stream-While-Populate RG ingest (`tenzza_storage_{begin,publish,commit}_rg_*`)
  6. `tenzza_expr_api.h` — 87 expression opcodes (`TENZZA_EOP_*`), `< 2 KB` program descriptor, `tenzza_expr_*`, plus additive StageIR SQL fusion entrypoints (`tenzza_stage_exec_{post_agg_topk,hash_build,multi_sink}`)
  7. `tenzza_string_api.h` — S1–S5 string engine, regex/replace/concat/cast/fused chains
  8. `tenzza_agg_api.h` — A0–A8 + extended aggregations + 3 relocated resident fixed-agg fast paths
  9. `tenzza_join_api.h` — J1–J6 hash joins + SIP Bloom pushdown
  10. `tenzza_sort_api.h` — Unbounded multi-key, filtered, and expr-filtered sort/Top-N
  11. `tenzza_window_api.h` — Window framing, batch eval, bounded frames, QUALIFY Top-K
  12. `tenzza_setop_api.h` — `UNION`/`INTERSECT`/`EXCEPT` + composable filter/project

### 4. EXPR Engine Six-Tier Ladder (`E0 -> E5`, `engine/expr/`)

| Tier | Component | Responsibility |
|---|---|---|
| **E0** | `tiny_alu` | Zero-`CALL`, `<= 80` register, L1-I-cache inline evaluator across Filter, Projection, JoinResidual, SortKey, ZeroMat, and ExtAgg + `DECIMAL` magic div/mod. |
| **E1** | `lift_aot` (domain lift) | Algebraic linearity + `!seg_has_null`-gated RLE lift + dictionary unique-domain evaluation over `VARCHAR_DICT_TRANSIENT` zero-copy `d_row_codes`. |
| **E2** | `lift_aot` + `engine/tilelang/` | Offline build-time TileLang AOT expression templates (`tl_expr_*`), 0 ms cold start, byte-exact CI sync. |
| **E3** | `fast_kernels` / `bytecode_vm` / `inline_eval` | `< 2 KB` `__shared__` bytecode VM, register-unrolled fast path, 3-valued validity mask, direct `FixedComp` reads, atomic overflow flags, Plan-Scoped CSE, 87/87 opcodes. |
| **E4** | `microtile` | 64K-row `< 4 MiB` L2-resident micro-tile engine (`INT128`/`DECIMAL(38,s)`, 64 virtual regs, multi-stage `VARCHAR`, 2-pass Unicode case, GPU `JSON`, IANA TZDB `TIMESTAMPTZ`). |
| **E5** | `jit_codegen` | Pure-C++ `libnvrtc`/`libhiprtc` async Whole-Stage JIT (0 ms E3/E4 cold fallback, literal-free structural signature, strictly disabled under `Tier1Base`). |

**Expression semantics under optimization**

- For fixed-width `TRY`, the CUDA and ROCm microtile evaluator can return a validity mask for a completed pass. A conversion failure produces a null result even when a surrounding `COALESCE` would consume an ordinary input null. Errors outside `TRY` still propagate. Operators without row-level error reporting can use bounded retries followed by counted DuckDB evaluation.
- LIST admission, common subexpression elimination and execution use the same producer and consumer checks. For `regexp_extract_all`, `array_length` includes unmatched groups, `list_count` skips nulls and `any_value` returns the first participating capture. An empty capture counts as a value. Substring lowering preserves DuckDB's distinct ASCII and Unicode rules for clipping a slice.
- Window `AVG` keeps the scale of decimal inputs through final division. If hash execution declines a partitioned window, the executor checks sort and frame storage against available memory before retrying on smaller partitions.
- For wide `COUNT(DISTINCT expression)`, measured key bytes determine when to split a partition. A hash selects candidate rows. Exact key equality determines the result. The executor remaps selected rows through any preceding filter.
- Inspect `host_scalar_rows` in the status message when checking residency. Masked DuckDB evaluation includes connection-local random generators when volatile evaluation is permitted. A native fragment can contain host scalar work.

### 5. Observability & White-Box `EXPLAIN`: `tenzza_status()`, `tenzza_storage_stats()`, `tenzza_scheduler_stats()`, `tenzza_engine_info()`, `tenzza_last_profile_json()`

All telemetry functions are strictly **read-only / non-mutating** and hook-exempt under strict `--mode gpu --require-native`:
- **`tenzza_status()` (26 columns)**: `extension_version`, `execution_mode`, `required`, `device`, `engine_loaded`, `gpu_available`, `gpu_device_count`, `active_cpu_threads`, `max_cpu_cores`, `native_query_executions`, `cpu_fallback_executions`, `native_physical_children`, `selected_engine`, `physical_variant`, `kernel_tier`, `operator_family`, `support_code`, `support_message`, `expression_fusion_policy`, `expression_fusion_selected`, `captured_plans`, `last_plan_json`, `native_scan_time_ns`, `native_append_time_ns`, `native_compute_time_ns`, `last_error`.
- **`tenzza_storage_stats()` (9 columns)**: `rg_pruned`, `rg_loaded`, `col_layout`, `compressed_segs_loaded`, `rg_scan_fallback_count`, `eviction_count`, `resident_bytes`, `storage_backend`, `io_transport`.
- **`tenzza_scheduler_stats()` (16 columns, 0 `dlopen`)**: `scheduler_policy`, `active_scheduler`, `gpu_scheduler_available`, `io_transport`, `gpu_queries_executed`, `cpu_queries_executed`, `gpu_fallback_to_cpu_count`, `last_fallback_reason`, `waves_executed`, `subpages_read`, `subpages_skipped`, `coalesced_ios`, `ring_wait_us`, `spill_bytes`, `unspill_bytes`, `vram_pool_bytes`.
- **`tenzza_engine_info()` (10 columns, 0 `dlopen`, 0 network)**: `engine_mode`, `backend`, `readiness_code`, `engine_loaded`, `engine_path`, `expected_abi`, `loaded_abi`, `device_name`, `total_vram_bytes`, `install_hint` (paired with explicit `CALL tenzza_install_engine(...)`).
- **White-Box `EXPLAIN` & `tenzza_last_profile_json()`**: Exposes `execution_tier`, `planning_us`, `fired_rules`, `disabled_rules`, `stages`, `physical_strategies`, `shape_encoding_policy`, `distribution_policy`, `unified_cost_selected_ms`, `unified_cost_alt_ms`, `unified_cost_alt_strategy`, `aqe_triggers`, `vram_precheck_skipped`, `dict_vector_cols_emitted`, and `dict_vector_overcap_fallbacks`.

### 6. Permanent Static & Runtime Architectural Invariant Gates + 7-Pillar `verification/`

- **Static Invariant Gate (`tests/test_arch_invariants.py`, wired into `make lint`, pure-CPU `< 2.0s`)**:
  - Locks `SC-01` (12 C ABI headers, 27 `TenzzaColumnStoreAPI` slots, **199** exports), `SC-02` (0 raw FSST smem & RAII clones outside `stream_scoped_buf.hpp`), `SC-04` (0 raw float/`-0.0` canonicalizers & closed `VarcharNative` allowlist), `SC-07` (`< 15` non-exempt `disable_specializations` hits & 0 in forbidden layers), `SC-08` (0 uncanonicalized `.function.name` comparisons), `SC-09` (`executor/ <= 45,000` LOC, 5-dir `<= 112,000` LOC, `extension/src` files `<= 2,500` LOC, `engine/common` files `<= 1,500` LOC), `SC-12` (acyclic include DAG, pure-host `engine/common/` C++20 `-Werror`, and anti-hack over `engine/{common,metal}/`), `SC-18c` (0 stream-0 syncs & 0 `thread_local` statics in `pipeline_executor`/`aqe_runtime`/`operators/`/`engine/pipeline/**`), and `SC-19a/b/c/d` (0 `Try[A-Z]*` & 0 static estimate reads in `executor/`, conservative AOT gates, 0 raw `hipMemGetInfo` in `engine/{ops,expr,string}`).
- **Runtime Invariant Gate (`tests/test_arch_runtime_invariants.py`, wired into `make verify-quick`)**:
  - End-to-end GPU verification of `SC-05` (`planning_us` median `< 300 us`), `SC-06` (forced AOT variants + `INELIGIBLE_FORCED_VARIANT` fail-closed guard under `Tier1Base`), `SC-07` (bidirectional prepared-statement rebind + isolated `DS=1` zero-JIT/zero-eviction audit), `SC-08` (`TENZZA_ASSERT_ZERO_UNEXPECTED_HOST_SCALAR=1` + `levenshtein` `ALLOWED_MASKED_HOST` sentinel), `SC-17` (`tenzza_disable_rule` validation/rebind/reset, white-box `EXPLAIN`, `tenzza_verify_plan_invariants`), `SC-18c` (`< 500 us` VRAM pre-check, typed `GpuVramBudgetExceeded`, capped `DictionaryVector` emit, multi-morsel completeness, `AqeOverflowRetry`), and the **5-Distribution No-Cliff Matrix** (tiny/medium/high NDV, heavy Zipf skew `s ~ 1.8`, extreme `0.1%` vs `99%` filter selectivity).
- **Seven-Pillar `verification/` Platform**:
  1. `verification/differential/` — Seeded multi-profile + SQLGlot AST mutation + guided feedback + `ddmin`
  2. `verification/plan_fuzz/` — 3-level plan fuzzer, subplan equivalence verifier, and `ddmin` minimizer
  3. `verification/variants/` — Forced-variant (`TENZZA_FORCE_VARIANT`) Level-1 oracle matrix + additive `regressions/` corpus
  4. `verification/chaos/` — Fault injection, OOM fallback, tight-VRAM (`budgets=256`), concurrency & cancellation stress
  5. `verification/generalization/` — Schema/identifier/literal perturbation invariance & pure Tier-1 generalization benchmarks
  6. `verification/workloads/` — Canonical TPC-H (22Q), ClickBench (43Q), and `general_bank/` regression harnesses
  7. `verification/perf_gate/` — `tenzza`-native 100M 43Q / 39Q-vs-ClickHouse / Random-30Q regression gates

### 7. Packaging, Cross-DSO Linkage & Distribution

- **Split Sidecar vs Single-File Embedded Engine (`TENZZA_EMBED_ENGINE=ON`)**:
  - Default **split** packaging keeps `tenzza.duckdb_extension` thin (zero CUDA/ROCm SDK build requirement) and discovers `libtenzza_engine.{so,dylib}` lazily through `extension/src/abi/engine_loader.{hpp,cpp}` (`$TENZZA_ENGINE_LIBRARY` fail-closed override -> extension dir -> `<cache_dir>/v1.6/<backend>/` -> dev `engine/build/` -> bare soname).
  - **Embedded** builds (`-DTENZZA_EMBED_ENGINE=ON`, optional `-DTENZZA_EXTENSION_NAME=tenzza_rocm`, `-DTENZZA_EMBED_BACKEND=AUTO|CUDA|ROCM|METAL`) compile `libtenzza_engine_static.a` (`make -C engine build-static`, reusing `tenzza_engine_objs`), link it with `--whole-archive` / `-force_load`, and resolve all 199 frozen C ABI exports through the ASCII-sorted static table in `extension/src/abi/embedded_symbol_table.cpp` (`LookupEmbeddedEngineSymbol` and cold-safe `LookupEmbeddedEngineSymbolColdSafe`).
- **Self-Contained Static Linkage (`EXTENSION_STATIC_BUILD=ON`) & RTTI-Free Host Casts**:
  - `extension/Makefile` defaults to `-DEXTENSION_STATIC_BUILD=ON` on Linux so stock DuckDB CLI and Python load `tenzza.duckdb_extension` cleanly without `RTLD_GLOBAL`.
  - Under hidden symbol visibility (`-fvisibility=hidden -Wl,--exclude-libs,ALL`), `extension/src/compat/duckdb_host_cast.hpp` replaces cross-DSO `dynamic_cast` / `DynamicCastCheck` on DuckDB host types (`DuckTableEntry`, `DuckCatalog`, `DuckTransactionManager`, `TableScanBindData`, `MultiFileBindData`, `ParquetReader`) with pure-leaf RTTI-free checked downcasts.
- **Dual DuckDB `v1.3.0` / `v2.0.1` Build (`extension_config.cmake` & C++11/17 Floor)**:
  - Root `extension_config.cmake` registers `duckdb_extension_load(tenzza ...)` for standard DuckDB CMake integration.
  - `extension/CMakeLists.txt` preserves a strict `-std=c++11` source floor while matching DuckDB's standard (`-std=c++11` on `v1.3.0`, `-std=c++17`+ on `v2.0.1`+ with `TENZZA_DUCKDB_EXTENSION_LOADER_API` for `ExtensionLoader`), and gates internal C++ CTest executables via `TENZZA_BUILD_TESTS` (`OFF` default in CMake, `ON` in `extension/Makefile`).
- **Verified Engine Auto-Fetch (`extension/src/abi/engine_installer.{hpp,cpp}`)**:
  - Default-on lazy `LOAD tenzza;` (`tenzza_execution_mode = 'auto'`, `tenzza_auto_download = true`) never loads GPU drivers until the first eligible analytical query. On a cold cache, `EnsureEngineReady` probes GPU hardware (`ProbeGpuHardware`) strictly before network I/O, downloads compressed `.gz` engine sidecars via DuckDB `HTTPUtil` (+ in-mutex `httpfs` autoload for `https://`) under a single-flight mutex and POSIX `flock`, verifies both SHA-256 and 256-byte RSA-2048 signatures before streaming `GZipFileSystem` decompression and atomic `rename`, and exposes `tenzza_engine_info()` and `CALL tenzza_install_engine(...)`.
- **Signed Custom Repository Publishing & `manylinux_2_28` Portability**:
  - `scripts/build/sign_and_publish_repo.py` performs in-place RSA-2048 PKCS#1 v1.5 signing over DuckDB's exact two-level 1 MiB chunked SHA-256 (`534`-byte `duckdb_signature` custom section), writes DuckDB v2.0+ `/.well-known/duckdb-extension-repo.json`, publishes extension `.gz` paths plus signed `/engines/v<release>/v<abi>/<platform>/<backend>/` archives and `manifest.json`, and verifies entire repository trees.
  - `docker/Dockerfile.manylinux_2_28` builds both `engine/` and `extension/` on AlmaLinux 8 with aligned `gcc-toolset` (`CC`/`CXX`/`CUDAHOSTCXX`, shared `libgcc_s.so.1`, hidden `libstdc++_nonshared.a`) and enforces `GLIBC <= 2.28` and `GLIBCXX <= 3.4.25` via `scripts/build/verify_packaging.py --mode split|embedded --max-glibc 2.28 --max-glibcxx 3.4.25`.

---

## Source Map

| Path | Responsibility |
|---|---|
| `engine/include/` | 12 pure-C11 ABI headers (`tenzza_*.h`, 0 vendor types, 27-slot `TenzzaColumnStoreAPI`, **199** `tenzza_*` exports incl. 8 `tenzza_gpu_scheduler_*` exports, `tenzza_device_wrap_host_uma`, Stream-While-Populate RG ingest, StageIR SQL fusion, and additive `.tzdb` vNext Sub-Page wire structs/flags) |
| `engine/common/` | Pure-host C++20 (`-Wall -Wextra -Werror`) single-source semantics shared across CUDA, ROCm, and Metal 4 (`semantics/`, `storage_views/`, `text_and_format/`) |
| `engine/runtime/` | `device_probe.hip`, `gpu_compat.hpp` (incl. portable CUDA/ROCm system-scope atomics), `prim_compat.hpp`, `stream_scoped_buf.hpp`, `scratch_arena_pool.*`, `fast_pool.*`, `memory_arbitrator.*`, GPU codecs, CUB/rocPRIM primitives |
| `engine/pipeline/gpu_scheduler/` | Wave-Sliced Persistent Worker (`wave_worker.hip`, `scan_agg_wave.hip`, `sip_probe_wave.hip`, `spill_agg_wave.hip`), 64B Mapped SQ/CQ Ring (`ring_protocol.hpp`), Coalescing Host Proxy (`host_io_proxy.{hpp,hip}`: `io_uring` `O_DIRECT`/`pread`/GDS), and `.tzdb` Sub-Page decoders (`subpage_decode.hpp`) |
| `engine/metal/` | Apple Silicon Metal 4 / UMA backend (`libtenzza_engine.dylib`, incl. `metal_gpu_scheduler.mm` shared-UMA `GpuScheduler` with `m8::flush()`) sharing `engine/common/` and all 12 C11 ABI headers |
| `engine/storage/` | Compressed adaptive GPU column store (`column_store_*`), `fixed_comp_*`, `varchar_native_*`, `.tzdb` codecs (`tzdb_*`) |
| `engine/expr/`, `engine/string/` | EXPR engine (`E0`–`E5`, incl. pure-C++ `jit_codegen/`) and S1–S5 String engine |
| `engine/ops/{agg,join,sort,window,setop}/` | GroupBy (`A0`–`A8` + 3 relocated resident fast paths), Hash Join (`J1`–`J6` + SIP Bloom), multi-key Sort/Top-N, Window & QUALIFY, SetOps |
| `engine/tilelang/` | 5 active TileLang PrimFuncs (`fused_ops.py`) + vector PrimFuncs (`vector_ops.py`), offline generator (`generate_kernels.py`), `tl_runtime.hpp`, and committed `generated_kernels.{hpp,cu,hip}` and `generated_vector_kernels.{hpp,cu,hip}` |
| `engine/server/` | Minimal zero-GIL C++17 HTTP/1.1 TSV server (`tenzza_server.cpp`, header `X-Tenzza-Elapsed`) |
| `extension/src/{common,compat,plan,optimizer,planner,executor,storage,abi}/` | Acyclic strict `-std=c++11` DuckDB `v1.3.0` / `v2.0.1` extension (`tenzza.duckdb_extension`, root `extension_config.cmake`): `TenzzaSchedulerPolicy` (`common/`), RTTI-free cross-DSO host casts (`compat/duckdb_host_cast.hpp`), `GpuSchedulerRouteKind` (`plan/`), `LogicalPassManager` (10 rules), `PhysicalPassManager` (3 rules), `ColumnStatsProvider` + 6 O(N) Cost Selectors + `gpu_scheduler_eligibility.*` (`optimizer/`), `gpu_scheduler_lowerer.*` (`planner/`), `GpuPipelineExecutor` + `AqeRuntimeDriver::SelectActiveScheduler` + `GpuSchedulerAdapter` (`executor/`), MVCC-gated + `.tzdb` vNext `tzdb_subpage.*` storage adapters (`storage/`), central `abi/{engine_loader,embedded_symbol_table,engine_installer}.*`, 26-col `tenzza_status()`, 9-col `tenzza_storage_stats()`, 16-col `tenzza_scheduler_stats()`, 10-col `tenzza_engine_info()`, `tenzza_install_engine(...)`, and C++ `ctest` suite (`extension/tests/`) |
| `python/tenzza/` | Pure-Python public package with zero external tensor runtime dependencies (`tenzza.enable/load/connect/status/storage_stats/scheduler_stats/pin/unpin`, `SCHEDULER_VALUES`, `SCHEDULER_STATS_COLUMNS`, `TenzzaSchedulerStats`, `_probe.py`, `tenzza sql --scheduler` CLI) |
| `verification/` | 7-pillar verification platform (`core/`, `differential/`, `plan_fuzz/`, `variants/`, `chaos/`, `generalization/`, `workloads/`, `perf_gate/`) |
| `tests/` | Permanent static (`test_arch_invariants.py`) & runtime (`test_arch_runtime_invariants.py`) architectural invariant suites, `.tzdb` Sub-Page format & GPU-Scheduler contract/E2E/diff-corpus suites, poison fuzzer, Shape-First AQE/No-Cliff, MVCC boundary, C ABI tests (`tests/c_abi/`), and TileLang kernel tests |
| `scripts/` & `docker/` | Static CI guards (`check_anti_hack.py`, `check_rocm_portability.py`, `check_code_hygiene.py`, `check_tilelang_codegen.py`), `scripts/build/verify_packaging.py`, `scripts/build/sign_and_publish_repo.py`, `docker/Dockerfile.manylinux_2_28`, `bench/bench_gpu_scheduler_ooc.py`, `evolve/`, and `render_readme_charts.py` |
| `benchmarks/clickbench/` | Upstream `ClickHouse/ClickBench` drop-in suite, 3-stage tie-aware oracle (`verify_oracle.py`), random widening harness (`run_random_vs_clickhouse.py`), and archived results (`results/`) |
