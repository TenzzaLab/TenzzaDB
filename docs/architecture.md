# Architecture

**TenzzaDB** is a general-purpose, in-process single-GPU analytical SQL engine built as a native **DuckDB 1.3.0** extension (`tenzza.duckdb_extension`) paired with a pure-native C++20 / CUDA / AMD ROCm HIP compute engine (`libtenzza_engine.so`, zero third-party tensor runtime dependencies / zero runtime Python / zero TVM).

TenzzaDB is structured around five engineering moats:
1. **In-Process DuckDB Extension**: Runs inside your standard `duckdb.connect()` session (`tenzza.enable()`) while reusing DuckDB 1.3.0's full native protocol and client ecosystem (`.arrow()`, Polars, ADBC, CLI, Parquet, Vortex) without reinventing standalone database protocols.
2. **Compute Directly on Compressed Data**: Transfers compact encoded columns (`Constant`, `RLE`, `BitPacking`, `FSST`, `LocalDict`, `TransientDict`, `.tzdb` `TZDB0001`) over PCIe and executes filters, transforms, and aggregations directly on compressed/dictionary representations.
3. **Portable Pure Native C++ Runtime**: Compiles one unified C++20/HIP/CUDA codebase across NVIDIA CUDA (`sm_75`–`sm_90`) and AMD ROCm HIP (`gfx90a`/`gfx942`/`gfx1100`) behind **12 pure-C11 ABI headers** (`engine/include/tenzza_*.h`) with zero vendor stream/event types and clean unified-memory reservations (`TENZZA_BACKEND_METAL = 3`, `uint8_t unified_memory`, `.dylib` resolution) for Apple Silicon Mac (Metal 4 / UMA).
4. **4-Tier Performance Architecture + 7-Pillar Verification**: Pairs first-class general GPU operators (zero performance cliffs) with orthogonal fusion, offline TileLang AOT, and planned pure-C++ async JIT — guarded by static anti-hack, ROCm portability, zero-allowlist code hygiene, and tens of thousands of DuckDB differential, plan-fuzz, variant-matrix, and chaos checks.
5. **Open Lakehouse & Self-Evolving Kernels**: Direct scans over DuckDB, `.tzdb`, Parquet, and Vortex (expanding to Apache Iceberg, GPUDirect Storage, GPU JSON, IANA TZDB `TIMESTAMPTZ`, and GPU vector search), plus the built-in `tenzza-evolve` agent skill.

For the 1-to-1 reference of all 12 pure-C11 ABI headers, 5 active TileLang kernels, compressed encodings, and `tenzza_status()` telemetry, see [Operator Support Matrix](operator-support-matrix.md). For the M1–M7 & post-M7 M8 Apple Silicon roadmap, see [Roadmap](roadmap.md).

---

## High-Level Execution Flow

```mermaid
flowchart TD
    SQL["Standard SQL (tenzza.enable() / tenzza sql CLI / minimal tenzza_server)"]
    DUCK_FE["DuckDB 1.3.0 Frontend (Parser, Binder, Catalog, Logical Optimizer)"]
    HOOK["Optimizer Hook, Unified Fragment IR & FragmentPushdown (extension/src/planner/)"]
    OPT["KernelRegistry (1:M) & GPU-Aware Post-Optimizer (M3: GpuPostOptimizer + GpuCostModel + DagCteCache)"]
    DECISION{"GPU Native Lowering?"}
    FALLBACK["DuckDB 1.3.0 CPU Plan (selected_engine: duckdb, kernel_tier: duckdb_fallback)"]
    EXEC["PhysicalGpuFragmentSource / Operator + M3 Thin Governance (~350 LOC: cancel_bridge, GpuAdmissionGate, Pinned D2H)"]
    STORAGE["Compressed Storage (DuckDBSegmentAdapter, .tzdb TZDB0001, ParquetDirectAdapter, VortexDirectAdapter; M6: Iceberg + GDS -> io_uring -> pread)"]
    MEM["ScratchArenaPool & Unified VRAM Column Store (M2: MemoryArbitrator + HostSpill + SegmentCursor + MorselPipeline in M3)"]
    T1["Tier 1 — High-Performance General Operators (Branch-Free CUB/rocPRIM Primitives, 87/87 Expr VM E3/E4, General Hash/Radix/Sort/Window/SetOp)"]
    T2["Tier 2 — Compressed-Domain Specializations & 4-Axis Orthogonal AOT Fusion (TinyAlu E0, Domain Lift E1, TransientDict, L2Radix, ZeroMat, SWAR Strings)"]
    T3["Tier 3 — Offline Build-Time AOT (engine/tilelang/: 5 Active PrimFuncs -> generated_kernels.{hpp,cu,hip}, M6 Vector/ANN)"]
    T4["Tier 4 — Runtime Pure-C++ Async JIT (M7: engine/expr/jit_codegen/, dlopen libnvrtc/libhiprtc, 0 ms cold fallback)"]
    OUT["Zero-Copy DuckDB DataChunk (.arrow() / Polars / ADBC) + 26-Col tenzza_status() + 9-Col tenzza_storage_stats() + GPU EXPLAIN ANALYZE"]

    SQL --> DUCK_FE
    DUCK_FE --> HOOK
    HOOK --> OPT
    OPT --> DECISION
    DECISION -->|"mode=duckdb or unsupported under mode=auto"| FALLBACK
    DECISION -->|"Supported (or fail closed under mode=gpu / tenzza_required=true)"| EXEC
    EXEC --> STORAGE
    STORAGE --> MEM
    MEM --> T1
    MEM --> T2
    MEM --> T3
    MEM --> T4
    FALLBACK --> OUT
    T1 --> OUT
    T2 --> OUT
    T3 --> OUT
    T4 --> OUT
```

---

## Core Architectural Pillars

### 1. Four-Tier Synergistic Performance Architecture (90/5/5 Rule)

All GPU compute compiles into a single self-contained native library (`libtenzza_engine.so` on Linux, `libtenzza_engine.dylib` planned for macOS) linking only `cudart` (static on CUDA) or `hip::host` (ROCm) plus standard system libraries:

- **Tier 1 — High-Performance General Operators (Universal Floor, Zero Cliffs)**:
  - Branch-free CUB/rocPRIM tensor primitives (`engine/runtime/primitives_*.hip`), micro-tiled bytecode expression VM (`E3`/`E4`), general open-addressing and radix-partitioned GroupBy (`A4`–`A6`), chained & partitioned multi-key Hash Joins (`J2`/`J3`/`J5`/`J6`), unbounded multi-key mixed-type GPU Sort, native SQL Window, and Set Operations (`UNION`/`INTERSECT`/`EXCEPT`).
  - Engineered for coalesced memory access, shared-memory tiling, and direct reads of encoded `TenzzaColumnView`s — never slow scalar fallbacks. M4 closes 100% SQL coverage (87/87 opcodes, 2-pass Unicode case, full Thompson NFA regex with `\1..\9` captures, full SQL Window `RANGE`/`GROUPS`/`EXCLUDE`/`IGNORE NULLS`/`FILTER`, `STRING_AGG`/`LIST_AGG`/`ARRAY_AGG`, Range & ASOF Join, skewed 1:N expansion).
- **Tier 2 — Type/Encoding Specializations & 4-Axis Orthogonal AOT Fusion**:
  - Operates directly on VRAM-resident compressed layouts (`FIXED_COMP`, `VARCHAR_NATIVE_COMP`, `LocalDict`, `FSST`, and M2 `VARCHAR_DICT_TRANSIENT` zero-copy `d_row_codes` + `is_canonical` `u32` fast paths) with `< 1 ms` ZoneMap RowGroup pruning and `FixedComp` `SegmentCursor` (M2).
  - M5 introduces 4-axis orthogonal AOT fusion (`Source × Filter × Transform × Sink`), 15-byte inline `ShortStrKey128`, 32-bit packed narrow keys, `DECIMAL64/128` magic div/mod, universal `TinyAlu`, Star-Join `Chained Probe -> ZeroMat`, and single-pass `L2Radix` + bitmask distinct. Together, Tiers 1 & 2 cover ~90% of analytical SQL at **0 ms cold start**.
- **Tier 3 — Offline Build-Time AOT Codegen (TileLang, ~5%)**:
  - `engine/tilelang/fused_ops.py` holds the **5 active PrimFuncs** (`tl_expr_cond_affine_f64`, `tl_expr_date_trunc_min_i64`, `tl_expr_decimal_revenue_i64`, `tl_res_dense_count_i8`, `tl_string_hash_batch`), lowered offline via `engine/tilelang/generate_kernels.py` into pure C++/CUDA/HIP (`engine/tilelang/generated_kernels.{hpp,cu,hip}` guarded by `#ifdef TENZZA_GPU_BACKEND_ROCM`).
  - Zero Python, TVM, or TileLang runtime dependency in C++; verified byte-exact by `scripts/ci/check_tilelang_codegen.py --verify-codegen` via an isolated `CODEGEN_PYTHON` interpreter while keeping `.venv` 100% free of external Python tensor runtimes. Expands in M6 with sharded dense vector distance and IVF-PQ ANN PrimFuncs.
- **Tier 4 — Runtime Pure-C++ Online Async JIT (M7, ~5%)**:
  - `engine/expr/jit_codegen/` (`dlopen` `libnvrtc.so` / `libhiprtc.so` — zero hard link dependency, zero Python/TVM) for deeply nested expressions, arbitrary string chains, and unusual multi-op pipelines.
  - Cold misses execute immediately at 0 ms via Tier 1/2 while a background C++ thread compiles ~80–150 lines of C++/HIP in 15–40 ms into a bounded LRU cache keyed strictly by a **literal-free, table/column-name-free structural signature**.

### 2. EXPR Engine Six-Tier Ladder (`E0 -> E5`, `engine/expr/`)

| Tier | Component | Design & Milestone |
|---|---|---|
| **E0** | `tiny_alu` | Zero-`CALL`, `<= 80` register, L1-I-cache inline evaluator; expanded across Filter, Projection, JoinResidual, SortKey, ZeroMat, and ExtAgg + `DECIMAL` magic div/mod in M5. |
| **E1** | `lift_aot` (domain lift) | Algebraic linearity + `!seg_has_null`-gated RLE lift + dictionary unique-domain evaluation; wired into `VARCHAR_DICT_TRANSIENT` zero-copy `d_row_codes` sharing in M2. |
| **E2** | `lift_aot` + `engine/tilelang/` | Offline build-time TileLang AOT expression templates (`tl_expr_*`), 0 ms cold start, byte-exact CI sync. |
| **E3** | `fast_kernels` / `bytecode_vm` / `inline_eval` | `< 2 KB` `__shared__` bytecode VM, register-unrolled fast path, 3-valued validity mask, direct `FixedComp` reads, atomic overflow flags; Plan-Scoped CSE in M3, 87/87 opcode alignment in M4. |
| **E4** | `microtile` | 64K-row `< 4 MiB` L2-resident micro-tile engine (`INT128`/`DECIMAL(38,s)`, 64 virtual regs, multi-stage `VARCHAR`, `in_list`/`strftime`/`try_cast`); 2-pass Unicode case in M4; GPU `JSON` + IANA TZDB `TIMESTAMPTZ` in M6. |
| **E5** | `jit_codegen` | Pure-C++ `libnvrtc`/`libhiprtc` async Whole-Stage JIT (0 ms E3/E4 cold fallback, literal-free structural signature) in M7. |

### 3. Exactly 12 Pure-C11 ABI Headers (`engine/include/tenzza_*.h`)

All cross-boundary calls between `extension/` (strict `-std=c++11`, zero patches to `third_party/duckdb/`) and `engine/` (C++20 / CUDA / ROCm HIP, 0 warnings; C++23 canary verified) traverse **12 pure-C11 headers** (`typedef void *TenzzaStream;`, zero vendor CUDA/HIP/CUB/rocPRIM/DuckDB C++ types):

1. `tenzza_version.h` — ABI version, `TenzzaStatus`, `TenzzaBackendKind` (`CUDA=1`, `ROCM=2`, `METAL=3`), `TenzzaDeviceInfo` (incl. `uint8_t unified_memory`), `tenzza_device_{count,available,info}`, `tenzza_warmup_runtime`
2. `tenzza_types.h` — `TenzzaStream`, `TenzzaDType`, `TenzzaColumnStorageKind`, 104-byte `TenzzaColumnView`, `TenzzaTableDesc`, `TenzzaI128`, unified `TenzzaPredOp`
3. `tenzza_tzdb_format.h` — Byte-exact `.tzdb` (`TZDB0001`/`TZMB`/`TZFT`, `flags=0x0` default, `emit_agg_stats=false`) wire format
4. `tenzza_primitives_api.h` — 17 tensor primitives (`tenzza_prim_*`), device/pool memory ops (`tenzza_device_*`, `tenzza_memcpy_*`, `tenzza_pool_*`), base128 leases
5. `tenzza_storage_api.h` — **Pure Storage/Cache/Codec vtable ONLY (0 operator slots; exact 27-slot `TenzzaColumnStoreAPI`)**, GPU/CPU block & TZDB codecs, `tenzza_storage_*`
6. `tenzza_expr_api.h` — 87 expression opcodes (`TENZZA_EOP_*`), `< 2 KB` program descriptor, `tenzza_expr_*`
7. `tenzza_string_api.h` — S1–S5 string engine, regex/replace/concat/cast/fused chains, `tenzza_string_*`
8. `tenzza_agg_api.h` — A0–A8 + extended aggregations + the **3 relocated resident fixed-agg fast paths** (`tenzza_agg_res_{fixed_multi,fixed_count_topn,distinct_i64}`)
9. `tenzza_join_api.h` — J1–J6 hash joins + SIP Bloom pushdown (`tenzza_join_*`)
10. `tenzza_sort_api.h` — Unbounded multi-key, filtered, and expr-filtered sort/Top-N (`tenzza_sort_*`)
11. `tenzza_window_api.h` — Window framing, batch eval, bounded frames, QUALIFY Top-K (`tenzza_window_*`)
12. `tenzza_setop_api.h` — `UNION`/`INTERSECT`/`EXCEPT` + composable filter/project (`tenzza_setop_*`, `tenzza_ra_filter_project`)

### 4. DuckDB 1.3.0 Protocol Reuse & Thin GPU Governance (M3)

Rather than building custom Arrow Flight SQL, PG Wire, or multi-tenant server layers, TenzzaDB reuses DuckDB 1.3.0's native driver ecosystem (Python, CLI, `.arrow()`, Polars, ADBC, ODBC, JDBC) and keeps `engine/server/tenzza_server.cpp` minimal (HTTP/1.1 TSV + `/health` with `X-Tenzza-Elapsed` for ClickBench drop-in compliance). In **M3**, three focused GPU governance layers (~350 LOC total) complete concurrent production operation:
- **`cancel_bridge` + `CancellationToken` (~150 LOC)**: Bridges DuckDB `ClientContext::interrupted` (`con.interrupt()`, Ctrl-C) to Host `std::atomic<bool>` + mapped device `volatile uint32_t *d_abort_flag`, aborting active morsels/kernels/IO in `< 2 ms` with 0 VRAM leaks and 0 sticky errors.
- **`GpuAdmissionGate` (~200 LOC)**: VRAM-aware fast/heavy lane concurrency semaphore integrated with `MemoryArbitrator` + `GpuCostModel`, fully interruptible while queued.
- **Fast Pinned D2H `DataChunk` Output**: Saturates zero-copy `.arrow()` / ADBC / Polars result consumption.

### 5. Observability: 26-Column `tenzza_status()` & 9-Column `tenzza_storage_stats()`

Both table functions are strictly **read-only / non-mutating** (calling them never increments counters or overwrites `last_plan_json` / `selected_engine`):
- **`tenzza_status()` (26 columns)**: `extension_version`, `execution_mode`, `required`, `device`, `engine_loaded`, `gpu_available`, `gpu_device_count`, `active_cpu_threads`, `max_cpu_cores` (dynamic `std::thread::hardware_concurrency()`, never hardcoded `8`), `native_query_executions`, `cpu_fallback_executions`, `native_physical_children`, `selected_engine`, `physical_variant`, `kernel_tier`, `operator_family`, `support_code`, `support_message`, `expression_fusion_policy`, `expression_fusion_selected`, `captured_plans`, `last_plan_json`, `native_scan_time_ns`, `native_append_time_ns`, `native_compute_time_ns`, `last_error`.
- **`tenzza_storage_stats()` (9 columns)**: `rg_pruned`, `rg_loaded`, `col_layout`, `compressed_segs_loaded`, `rg_scan_fallback_count`, `eviction_count`, `resident_bytes`, `storage_backend`, `io_transport`.

### 6. Seven-Pillar `verification/` Platform

All verification modules share `verification/core/` (independent DuckDB oracle, tie-aware comparator, pure-native GPU probe delegating to `tenzza._probe`, telemetry parser):
1. `verification/differential/` — Seeded multi-profile (`uniform`, `skew`, `nulls`, `empty`, `wide`, `nonfinite`, etc.) + SQLGlot AST mutation + guided feedback + `ddmin` differential testing
2. `verification/plan_fuzz/` — 3-level plan fuzzer, subplan equivalence verifier, and Zeller `ddmin` minimizer
3. `verification/variants/` — Forced-variant (`TENZZA_FORCE_VARIANT`) Level-1 oracle matrix + additive-only `regressions/` corpus
4. `verification/chaos/` — Fault injection, OOM fallback, tight-VRAM (`budgets=256`), concurrency & cancellation stress
5. `verification/generalization/` — Schema/identifier/literal perturbation invariance & pure Tier-1 generalization benchmarks
6. `verification/workloads/` — Canonical TPC-H (22Q) and ClickBench (43Q) verification harnesses
7. `verification/perf_gate/` — `tenzza`-native 100M 43Q / 39Q-vs-ClickHouse / Random-30Q regression gates

### 7. Zero-Cost Apple Silicon Mac (Metal 4 / UMA) Architectural Boundaries

To enable a clean **post-M7 M8** Apple Silicon Metal backend (`macOS arm64`, verified on `ssh macbook-air`) without refactoring core APIs later:
1. All 12 `engine/include/tenzza_*.h` headers are vendor-type-free (`TenzzaStream = void*`), reserve `TENZZA_BACKEND_METAL = 3` and `uint8_t unified_memory` in `TenzzaDeviceInfo`, and `extension/src/abi/engine_loader.cpp` + `python/tenzza/_probe.py` resolve `libtenzza_engine.dylib` on `darwin`.
2. M2 `MemoryArbitrator` honors `unified_memory` for zero-copy UMA buffers (`H2D/D2H = 0 ms`).
3. `<cub/...>` / `<rocprim/...>` stay encapsulated inside `engine/runtime/primitives*` so MSL primitives plug into the same boundary.
4. M7 `engine/expr/jit_codegen` separates literal-free structural IR & cache signature generation from the `CudaHipEmitter` backend so an `MslEmitter` (`MTLDevice::newLibraryWithSource`) drops in cleanly.

---

## Source Map

| Path | Responsibility |
|---|---|
| `engine/include/` | 12 pure-C11 ABI headers (`tenzza_*.h`, 0 vendor types, 0 operator slots in `tenzza_storage_api.h`) |
| `engine/runtime/` | `device_probe.hip`, `gpu_compat.hpp`, `prim_compat.hpp`, `duckdb_semantics.hpp`, `scratch_arena_pool.*`, `fast_pool.*`, GPU codecs (`gpu_codec_*`, `gpu_zstd.*`), branch-free CUB/rocPRIM tensor primitives (`primitives_*.hip`, `device_pool_alloc.hip`) |
| `engine/storage/` | Compressed adaptive GPU column store (`column_store_*`), `fixed_comp_*`, `varchar_native_*`, `.tzdb` codecs (`tzdb_*`) |
| `engine/expr/`, `engine/string/` | EXPR engine (`E0`–`E5`) and S1–S5 String engine |
| `engine/ops/{agg,join,sort,window,setop}/` | GroupBy (`A0`–`A8` + 3 relocated resident fast paths), Hash Join (`J1`–`J6` + SIP Bloom), multi-key Sort/Top-N, Window & QUALIFY, SetOps |
| `engine/tilelang/` | 5 active TileLang PrimFuncs (`fused_ops.py`), offline generator (`generate_kernels.py`), `tl_runtime.hpp`, and committed `generated_kernels.{hpp,cu,hip}` |
| `engine/server/` | Minimal zero-GIL C++17 HTTP/1.1 TSV server (`tenzza_server.cpp`, header `X-Tenzza-Elapsed`) |
| `extension/src/{planner,executor,storage,abi}/` | Strict `-std=c++11` DuckDB 1.3.0 extension (`tenzza.duckdb_extension`): optimizer hook, 26-col `tenzza_status()`, 9-col `tenzza_storage_stats()`, `Fragment IR`/`FragmentPushdown`, `PlanJsonSerializer`, `KernelRegistry`, `DuckDB`/`.tzdb`/`Parquet`/`Vortex` storage adapters, and 9 modern C++ `ctest` targets (`extension/tests/`) |
| `python/tenzza/` | Pure-Python public package with zero external tensor runtime dependencies (`tenzza.enable/load/connect/status/storage_stats/pin/unpin`, `_probe.py`, `tenzza sql` CLI) |
| `verification/` | 7-pillar verification platform (`core/`, `differential/`, `plan_fuzz/`, `variants/`, `chaos/`, `generalization/`, `workloads/`, `perf_gate/`) |
| `tests/` | Cohesive core pytest suites + 9 modern pure-native C ABI tests (`tests/c_abi/`) + `tests/test_tilelang_kernels.py` |
| `scripts/` | Static CI guards (`check_anti_hack.py`, `check_rocm_portability.py`, `check_code_hygiene.py`, `check_tilelang_codegen.py`), `verify_packaging.py`, `evolve/` (`profile_workload.py`, `verify_candidate.py`), and `render_readme_charts.py` |
| `benchmarks/clickbench/` | Upstream `ClickHouse/ClickBench` drop-in suite, 3-stage tie-aware oracle (`verify_oracle.py`), random widening harness (`run_random_vs_clickhouse.py`), and archived results (`results/`) |
