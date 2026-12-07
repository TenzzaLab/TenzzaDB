# Architecture

**TenzzaDB *(formerly TQEX)*** is a general-purpose GPU analytical SQL engine combining **DuckDB 1.3.0** (SQL frontend, catalog, logical optimization, and transparent CPU fallback) with an Oracle-verified **Three-Tier Execution Architecture**, **Pluggable Compressed Storage** (`DuckDB`, `Parquet`, `Vortex`), a **Multi-Stream `ScratchArenaPool`**, a **Declarative `KernelRegistry` (1:M)**, and a **Compressed Adaptive GPU Column Store** supporting both **NVIDIA CUDA** and **AMD ROCm HIP**. *(Internal extension, C ABI, and telemetry symbols retain the `tqex` prefix.)*

For the complete 1-to-1 list of all 9 public C ABI headers, 28 AOT TileLang kernels, DuckDB 1.3.0 / Parquet / Vortex compression support, and `operator_family` / `physical_variant` telemetry names, see the [Operator Support Matrix](operator-support-matrix.md). To add a new fused GPU kernel or run the SkySynth `tenzza-evolve` autonomous kernel evolution loop, see [Extending Kernels](extending-kernels.md).

---

## High-Level Execution Flow

```mermaid
flowchart TD
    SQL["Standard SQL (tenzza sql CLI / Python API / Zero-GIL C++ tenzza_http_server)"]
    DUCK_FE["DuckDB 1.3.0 Frontend (Parser, Binder, Catalog, Logical Optimizer)"]
    HOOK["Optimizer Hook, Unified Fragment IR & Bottom-Up FragmentPushdown (tqex_optimizer_hook.cpp, fragment_pushdown.cpp)"]
    REG["Declarative 1:M KernelRegistry & Cost-Model Selector (10 LogicalOpClasses -> physical_variant)"]
    DECISION{"Whole-Query Native Support?"}
    AUTO_PUSH{"mode=auto Fragment Pushdown?"}
    FALLBACK["DuckDB 1.3.0 CPU Plan (kernel_tier: duckdb_fallback, physical_variant: duckdb)"]
    FRAG_OPS["PhysicalGpuFragmentSource / PhysicalGpuFragmentOperator (childless leaf or streaming DataChunk op)"]
    ROOT["Childless Whole-Query Root (PhysicalTqexExecution / PhysicalGpuFragmentSource, 0 children)"]
    STORAGE["Pluggable CompressedStorageSource (DuckDBSegmentAdapter, ParquetDirectAdapter, VortexDirectAdapter) + AsyncIoTransport (GDS / io_uring / pread) + gpu_codec.hip (SNAPPY / LZ4_RAW / libnvcomp)"]
    POOL["Multi-Stream ScratchArenaPool (K=4..8 Fast/Heavy Slots, Single-Flight Coalescing) + 4x32 MiB PinnedRingPool"]
    TIER1["Tier 1 (fused): Compressed-Domain Native Fast Kernels (COL_FIXED_COMP, COL_VARCHAR_NATIVE_COMP, GpuSparseRgCache, S1/S4/S5, E1, A0..A3/A7/A8, J1/J4)"]
    TIER2["Tier 2 (fused): Declarative TileLang AOT Fused Templates (28 .cu/.hip kernels) + Expr Engine E2/E3 Bytecode VM / E4 64K Micro-Tile + String S2/S3"]
    TIER3["Tier 3 (tcr_pipeline): Zero-LibTorch Native TCR Primitives & Composable RA on CUB/rocPRIM (A4..A6, J2/J3/J5/J6, GPU Sort, TcrWindow, TcrSetOps)"]
    STORE["Single-Instance Adaptive GPU Column Store (FastGpuColumnStoreAPI, Unified LRU Budget)"]
    OUT["DuckDB Result Chunks + 73-Col tqex_hook_status() (col 73 physical_variant) + 9-Col tqex_storage_stats()"]
    ORACLE["DuckDB 1.3.0 Oracle & 3-Level SQL Generator + Zeller ddmin Minimizer"]

    SQL --> DUCK_FE
    DUCK_FE --> HOOK
    HOOK --> REG
    REG --> DECISION
    DECISION -->|"--mode duckdb or unsupported under --mode auto"| AUTO_PUSH
    AUTO_PUSH -->|"No"| FALLBACK
    AUTO_PUSH -->|"Yes (leaf source / streaming GPU fragment)"| FRAG_OPS
    DECISION -->|"Supported (or fail closed under --require-native)"| ROOT
    ROOT --> STORAGE
    FRAG_OPS --> STORAGE
    STORAGE --> POOL
    POOL --> TIER1
    POOL --> TIER2
    POOL --> TIER3
    TIER1 <--> STORE
    TIER2 <--> STORE
    TIER3 <--> STORE
    FALLBACK --> OUT
    FRAG_OPS --> OUT
    TIER1 --> OUT
    TIER2 --> OUT
    TIER3 --> OUT
    OUT -.->|"Continuous 3-Level Differential & TLP Verification"| ORACLE
```

---

## Core Architectural Contracts

### 1. Three-Tier Execution Architecture (Zero-LibTorch GPU Production)

Analytical SQL spans compressed-domain memory-bandwidth-bound scans, deeply nested scalar/string expressions, and multi-way relational DAGs (joins, windows, set operations, unbounded multi-key sorts). TenzzaDB organizes all native GPU execution into three zero-LibTorch tiers compiled exclusively into `libtqex_rocm_fast.so` (while freezing legacy ATen/LibTorch `libtqex_libtorch.so` strictly for CPU-only CI and secondary reference oracle verification):

#### Tier 1 (`kernel_tier = "fused"`): Compressed-Domain Native Fast Kernels
- Operates directly on VRAM-resident compressed storage layouts with zero CPU decompression:
  - **`COL_FIXED_COMP`**: Persistent `Constant`, `RLE` (run-weight shortcuts strictly gated on `!seg_has_null`), 4-mode `BitPacking` (`CONSTANT`, `CONSTANT_DELTA`, `DELTA_FOR`, `FOR`), and `Uncompressed` segments + per-segment validity bitmaps + DuckDB storage ZoneMaps (Tier A direct compressed/RLE kernels + Tier B `0.3–1.0 ms` GPU warp-unpack `lazy_flat` or 2M-row VRAM scratch tile streaming).
  - **`COL_VARCHAR_NATIVE_COMP`**: Raw bitpacked `LocalDict` with GPU-precomputed `local_entry_weights`, register-only early-exit `FSST` (`sym_len` byte `STRLEN`, `sym_utf8_len` UTF-8 codepoint `LENGTH`, `sym_has_newline[4]` host extraction), backwards in-block `Uncompressed`, and per-segment fail-closed flat fallback on `> 4 KB` overflow strings.
  - **`GpuSparseRgCache`**: Per-RowGroup sparse slices surviving `< 1 ms` zero-pin `RowGroupPruner` / `OrderRowGroupsForTopK`, sharing one LRU clock and `TQEX_GPU_STORE_BUDGET_BYTES` budget with full columns.
  - **Operator variants**: String Engine `S1` (compressed `LocalDict`/`FSST`), `S4` (exact-lex dictionary + bounded LUTs), `S5` (2-level L2 Blocked Bloom Top-K + late materialization); Expr Engine `E1` (algebraic linearity, `!seg_has_null`-gated RLE lift, dict-domain lift); GroupBy `A0..A3`/`A7`/`A8`; Join `J1` (SMEM broadcast) and `J4` (Blocked Bloom & ZoneMap pushdown).

#### Tier 2 (`kernel_tier = "fused"`): Declarative TileLang AOT Fused Templates & Bytecode/Micro-Tile Expr Engine
- **28 AOT-compiled TileLang kernels** authored once in `native/tilelang/tcr_fused_ops.py` and lowered ahead-of-time via `native/tilelang/generate_kernels.py` into byte-exact `native/src/tqex_tl_tcr_generated_cuda.cu` (NVIDIA CUDA), `native/src/tqex_tl_tcr_generated_hip.hip` (AMD ROCm HIP), and `native/src/tqex_tl_tcr_generated.hpp` — with **zero** runtime Python, TVM, or TileLang dependency in C++.
- **Expr Engine (`E2..E4`, `native/include/tqex_expr_engine_c_api.h`, `native/expr_engine/`)**:
  - `E2`: Declarative TileLang AOT fused templates (`tl_expr_cond_affine_f64`, `tl_expr_date_trunc_min_i64`, `tl_expr_decimal_revenue_i64`).
  - `E3`: `< 2 KB` constant/shared-memory 64-bit register-inline bytecode VM (`reg[16]` + 3-valued `valid_mask` + `VARCHAR` slice descriptors + atomic `TQEX_EXPR_OVERFLOW_OUT_OF_RANGE` -> DuckDB `OutOfRangeException`).
  - `E4`: 64K-row `< 4 MiB` L2 micro-tile evaluator on `ScratchArenaPool` for `INT128`/`DECIMAL(38,s)`, wide 64-register DAGs, and multi-stage `VARCHAR`-producing expressions with zero full-table intermediates.
- **String Engine (`S2..S3`, `native/include/tqex_string_engine_c_api.h`, `native/string_engine/`)**:
  - `S2`: Contiguous TCR flat byte-stream (`char_arr + offsets + lengths`), coalesced Head+Tail prefilter, `bucketize` cross-row boundary filter, recursive multi-`%` `Step-Like` matcher, and DuckDB 1.3.0 UTF-8 `SUBSTRING`.
  - `S3`: Base-257 7-byte exact order-preserving radix (`257^7 - 1 < INT64_MAX`) + 8-byte big-endian `Prefix64` sentinel + exact tie-breaker.
- **Mandatory DuckDB 1.3.0 Semantic Parity & Collation Guards**: Centralized in device-only `native/runtime/duckdb_semantics.hpp` (`NaN == NaN` in grouping/join/set-op, `NaN > +Inf` in sort, `-0.0 == +0.0`, `/` `+inf`/`-inf`/`NaN` on `/0`, `//`/`%` returning `NULL` on `/0`, checked overflow flags) and `StringType::GetCollation(type).empty()` failing closed cleanly on non-binary collations (`COLLATE NOCASE`).

#### Tier 3 (`kernel_tier = "tcr_pipeline"`): Zero-LibTorch Native TCR Primitives & Composable RA on CUB/rocPRIM
- **10 Zero-Copy Native TCR Primitives (`native/include/tqex_tcr_primitives_c_api.h`, `native/tcr/tcr_primitives_{core,adv}.hip`)**: `tcr_gather`, `tcr_select_nonzero`, `tcr_prefix_sum`, `tcr_radix_sort`, `tcr_merge_sort`, `tcr_rle_unique`, `tcr_binary_search`/`tcr_repeat_interleave`, `tcr_reduce_by_key`, `tcr_histogram_scatter`, and `tcr_elementwise_where`, built over portable `<cub/cub.cuh>` (CUDA) vs `<rocprim/rocprim.hpp>` (AMD ROCm) isolated strictly inside device-TU-only `native/runtime/tcr_prim_compat.hpp` (hard `#error` if included from host `.cpp`, keeping `make -C native canary-cxx23` 0 warnings).
- **Multi-Variant GroupBy (`A4..A6`), Complex Join (`J2`/`J3`/`J5`/`J6`), Unbounded Multi-Key GPU Sort, `TcrWindow` & `TcrSetOps`**:
  - `A4` lock-free 64-bit open-addressing multi-key hash + carry-safe 128-bit accumulators + `owner_row_id` exact byte verification; `A5` tight-VRAM streaming radix-partitioned GroupBy (0 OOM under 256 MiB); `A6` sort + Base-257; 3-tier `COUNT(DISTINCT)` and Welford `VAR`/`STDDEV`.
  - `J2` lock-free chained probe up to 8-way star/snowflake with zero-materialization `Probe -> Expr -> Agg` sink; `J3` streaming radix-partitioned join; `J5` Sort-Range & bounded GPU `NESTED_LOOP_JOIN`; `J6` skew-resilient warp-cooperative chain probe (`chain_len > 64`) + 2-pass chunked scatter across 1..16 mixed keys (including heterogeneous string encodings `FSST ⋈ LocalDict ⋈ Flat ⋈ GlobalDict`) and all 8 SQL join kinds (`INNER`/`LEFT`/`RIGHT`/`FULL`/`SEMI`/`ANTI`/`MARK`/`SINGLE` with `TQEX_JOIN_SINGLE_MULTI_MATCH` -> DuckDB `InvalidInputException`).
  - General unbounded multi-key mixed-type GPU `Sort` (`tqex_sort_v2_c_api.h`), `TcrWindow` with 3 explicit SQL framing modes (`FULL_PARTITION`, `ROWS UNBOUNDED..CURRENT`, `RANGE UNBOUNDED..CURRENT` peer-group broadcast via `tcr_rle_unique`, fail-closed on `GROUPS`/bounded offsets/`EXCLUDE`/`IGNORE NULLS`/`FILTER`), and exact bag/set `TcrSetOps` (`UNION [ALL]`, `INTERSECT [ALL]`, `EXCEPT [ALL]`).

---

### 2. Unified `Fragment IR`, Bottom-Up `FragmentPushdown` & Declarative `KernelRegistry` (1:M)

1. **Whole-Query Ownership & Unified `FragmentPushdown`** (`duckdb_extension/src/planner/fragment_ir.{hpp,cpp}`, `fragment_pushdown.{hpp,cpp}`, `duckdb_extension/src/runtime/physical_gpu_fragment.{hpp,cpp}`):
   - Whole-query native plans (`WHOLE_QUERY_ROOT` under `tqex-gpu`, `tqex-hybrid`, `--require-native`, or whole-query `auto`) remain strictly **childless** (`native_physical_children == 0`) and fail closed with a stable `TqexSupportCode` when unsupported.
   - Under `--mode auto` when `!require_native`, unified bottom-up `FragmentPushdown` replaces eligible subgraphs with childless leaf sources (`PhysicalGpuFragmentSource`, superseding `PhysicalTqexSubtree`, preserving `TQEX_GPU_SUBTREE_PUSHDOWN` and `FORCE_CPU_FALLBACK`) or streaming non-leaf GPU operators (`PhysicalGpuFragmentOperator`, ingesting DuckDB `DataChunk` children with exact `native_physical_children` accounting).
2. **Declarative 1:M `KernelRegistry` & Cost-Model `KernelSelector`** (`duckdb_extension/src/runtime/kernel_registry.{hpp,cpp}`, `kernel_selector.cpp`):
   - Maps **10 bounded `LogicalOpClass`es** (`SCAN_FILTER`, `EXPR_EVAL`, `STRING_OP`, `GROUPED_AGG`, `UNGROUPED_AGG`, `HASH_JOIN`, `SORT_TOPN`, `WINDOW`, `SET_OP`, `LIMIT_OFFSET`) onto specialized `PhysicalKernelDescriptor` variants via eligibility predicates and microsecond cost estimators.
   - Preserves all backwards-compatible `operator_family` telemetry names while emitting additive **column 73 `physical_variant`** (`VARCHAR`) in `tqex_hook_status()` (`duckdb_extension/src/tqex_hook_status.cpp`) and honoring fail-closed `TQEX_FORCE_PHYSICAL_VARIANT=<variant_id>` overrides for Level-1 oracle testing.

---

### 3. Pluggable Compressed Storage, `AsyncIoTransport` & Two-Layer GPU Codec

Implemented in `duckdb_extension/src/storage/` (strict `-std=c++11`, zero patches to `third_party/duckdb`) and `native/runtime/gpu_codec.hip`:

1. **`CompressedStorageSource` & `StorageSourceFactory`**:
   - **`DuckDBSegmentAdapter`** (`duckdb_130_adapter.{hpp,cpp}` + `duckdb_segment_reader.hpp`): Reads persistent DuckDB 1.3.0 `Constant`/`RLE`/`BitPacking`/`LocalDict`/`FSST`/`Uncompressed` segments + ZoneMaps on read-only checkpointed tables with zero CPU decompression, failing closed per-RowGroup on `ALP`/`ROARING`/`> 4 KB` overflow.
   - **`ParquetDirectAdapter`** (`parquet_direct_adapter.{hpp,cpp}`): Direct Zero-Ingest Parquet execution using DuckDB 1.3.0's exported `ParquetReader`/`FileMetaData` (zero Arrow/PyArrow dependency), `< 1 ms` Footer/ColumnIndex pruning, `DATA_PAGE_V1/V2`, `PLAIN`/`RLE_DICTIONARY`/`DELTA_BINARY_PACKED`, and strict fail-closed guards on remote FS (`s3://`/`http://`/`gs://`/`hf://`), `hive_partitioning`, virtual columns, `union_by_name`, encrypted files, nested `LIST`/`STRUCT`/`MAP`, and `INT96`.
   - **`VortexDirectAdapter`** (`vortex_direct_adapter.{hpp,cpp}`, `vortex_flatbuffers_parser.hpp`, `vortex_table_function.{hpp,cpp}`): Exposes `read_vortex('<path>.vortex')` via a zero-dependency C++11 FlatBuffers parser reading Linux Foundation `vortex-data` `VTXF` magic/footers and mapping FastLanes (`BitPacking`/`FOR`/`Delta`/`RLE`/`Constant`) + `FSST` 1:1 into `COL_FIXED_COMP` / `COL_VARCHAR_NATIVE_COMP`, failing closed cleanly on `UNSUPPORTED_VORTEX_LAYOUT`.
2. **`AsyncIoTransport`** (`async_io_transport.cpp`): Probes runtime `dlopen("libcufile.so.0")` (`gds`, rejecting compat double-buffering) -> `io_uring` prefetching into idle `PinnedRingPool` slots -> POSIX `pread` pool fallback.
3. **Two-Layer Cascaded GPU Decompression (`native/runtime/gpu_codec.hip`, `native/include/tqex_gpu_codec_c_api.h`)**: Warp/block-parallel CUDA/ROCm-portable batched GPU `SNAPPY` and `LZ4_RAW` decoders with strict per-tag device bounds checks (malformed/truncated pages fail closed cleanly via atomic device error flag — zero OOB VRAM writes) plus optional runtime `dlopen("libnvcomp.so")` for `ZSTD`/`GZIP`.

---

### 4. Multi-Stream `ScratchArenaPool`, Single-Flight Coalescing & Zero-GIL C++ HTTP Server

1. **Multi-Stream `ScratchArenaPool`** (`native/runtime/scratch_arena_pool.{hpp,hip}`):
   - Replaces legacy single global scratch serialization across all GPU operators with `K = 4..8` `ExecContextSlot`s (`TQEX_GPU_EXEC_SLOTS`, default `6`) reserved via **atomic/condition-variable lease tokens** (safe across cross-thread lifetimes such as `GpuDictBuilder`).
   - Reserves `>= 2` **Fast Lane** slots (`32–64 MiB` `d_scratch`) for anti-head-of-line-blocking P99 isolation alongside **Heavy Lane** dynamic VRAM-budget-accounted scratch borrowing (freed back on lease release so Fast Lane slots never bloat).
   - **Single-Flight Upload Coalescing** in `GpuStoreManager` deduplicates concurrent column uploads while waiting strictly outside `ExecContextSlot` and `PinnedSlotLease`.
   - **Strict Lock-Order Hierarchy** enforced across `gpu_upload_lock`, `tqex_fast_pool`, `ScratchArenaPool`, and `GpuStoreManager`:
     ```text
     upload_stripes[ascending_idx] -> PinnedRingPool::slot_mu -> ExecContextSlot lease -> Store().mu
     ```
     `Store().mu` remains metadata-only (evicted `shared_ptr` handles are destroyed outside the lock under unified `TQEX_GPU_STORE_BUDGET_BYTES` LRU accounting).
2. **Zero-GIL C++ Multi-Threaded HTTP/TSV Server** (`native/server/tenzza_http_server.cpp`, built via `make build-server`):
   - Lightweight POSIX-socket HTTP/1.1 server hosting one shared `duckdb::DuckDB` instance + per-worker `duckdb::Connection` pool (eliminating Python GIL contention under 10-connection concurrent QPS workloads) with full `/health`, `/load`, `/query`, `/status`, and `/data-size` protocol parity plus optional per-request `X-Query-Timeout-Ms` / `BENCH_TQEX_QUERY_TIMEOUT_MS` cancellation (`conn->Interrupt()` returning HTTP `408 Request Timeout`).

---

### 5. Extension-Native Production Hardening

1. **Writable-Table Incremental GPU Cache Invalidation** (`duckdb_extension/src/runtime/table_cache_invalidation.{hpp,cpp}` + `GpuColumnStoreAPI::{invalidate_table,evict_to_free}`):
   - Tracks per-table mutation epochs and clean checkpoint snapshots (`TableMutationRegistry`).
   - `INSERT` / `UPDATE` / `DELETE` / `CREATE TABLE` invalidate **only** the mutated table's cached GPU columns & sparse row-groups via `invalidate_table(table_hash, &freed)` while keeping unmodified sibling tables GPU-resident with zero stale reads; broad DDL (`ALTER`/`DROP`/`COPY`/`VACUUM`/`DETACH`) invalidates the active database cleanly, and `CHECKPOINT` restores clean residency automatically.
2. **Query Cancellation & Clean GPU OOM-to-CPU Fallback**:
   - Honors DuckDB `ClientContext::interrupted` (`conn.interrupt()`) across `PhysicalGpuFragmentSource`, `PhysicalGpuFragmentOperator`, `PhysicalTqexExecution`, `ExecuteTcrExecNode`, scan loops, and GPU download batches, unwinding RAII `TcrDeviceBuffer` handles with `0` leaked VRAM bytes (verified via `tqex_tcr_device_vram_stats_v1`).
   - Enforces `TQEX_GPU_VRAM_LIMIT_MB` (and deterministic fault injection `TQEX_TEST_FORCE_GPU_OOM_BYTES`) inside `tqex_tcr_device_alloc_v1`. On GPU VRAM OOM, `PhysicalGpuFragmentSource` evicts unpinned LRU cache entries via `evict_to_free` and retries once; if OOM persists, `mode="auto"` (without `require_native`) executes the stashed logical plan in-transaction via DuckDB's `PhysicalPlanGenerator` + `Executor` with `0` exceptions and `0` VRAM leak, while strict modes (`tqex-gpu` / `tqex-hybrid` / `require_native`) fail closed with `OutOfMemoryException("GPU_VRAM_OOM: ...")`.
3. **Native `EXPLAIN` / `EXPLAIN ANALYZE` GPU Profiling & Multi-SM/Multi-GFX Packaging**:
   - `PhysicalGpuFragmentSource::ParamsToString()` and `PhysicalTqexExecution::ParamsToString()` emit native `EXPLAIN` and `EXPLAIN ANALYZE` (text & JSON) GPU telemetry (`engine`, `operator_family`, `variant`, `storage`, `gpu_kernels`, `gpu_time_ms`, `rg_pruned`, `rg_loaded`, `oom_cpu_fallback`).
   - `native/CMakeLists.txt` supports portable `$ORIGIN` RPATH and `TQEX_RELEASE_FATBIN=ON` (`make build-release-fatbin`) targeting CUDA `sm_75/80/86/89/90 + compute_90` and ROCm `gfx90a/gfx942/gfx1100`, verified by `make verify-packaging` (`scripts/build/verify_packaging.py`).

---

### 6. Observability: 73-Column `tqex_hook_status()` & Race-Free 9-Column `tqex_storage_stats()`

Both table functions are exempted in `PlanContainsStatusFunction` and `PhysicalPlanContainsStatusFunction` (`tqex_optimizer_hook.cpp`), so querying either never wipes prior telemetry or triggers a fallback:

1. **73-Column `tqex_hook_status()`** (`duckdb_extension/src/tqex_hook_status.cpp`): Preserves all 72 legacy columns (`requested_mode`, `selected_engine`, `support_code`, `native_physical_children`, `cpu_fallback_executions`, `kernel_tier`, `operator_family`, replay cache counters) and appends column 73 **`physical_variant`** (`VARCHAR`).
2. **9-Column `tqex_storage_stats()`** (`duckdb_extension/src/tqex/execution/duckdb_storage_stats.{hpp,cpp}`): Backed by connection-local `TqexStorageStatsState` bound via `ScopedStorageStatsContext` (race-free under `parallel=4`), reporting `rg_pruned`, `rg_loaded`, `col_layout`, `compressed_segs_loaded`, `rg_scan_fallback_count`, live global `eviction_count` & `resident_bytes`, plus **`storage_backend`** (`duckdb`/`parquet`/`vortex`) and **`io_transport`** (`gds`/`io_uring`/`pread`). `tenzza sql --show-status` merges `storage_backend`, `io_transport`, `rg_pruned`, and `rg_loaded` directly into the stderr JSON payload.

---

## Source Map

| Path | Responsibility |
|---|---|
| `tqex/connection.py`, `tqex/cli.py` | Thin DuckDB 1.3.0 Python driver (`status()`, `storage_stats()`), `RTLD_GLOBAL` symbol bridge, `tenzza` / `tqex` CLIs (`--show-status` merged telemetry) |
| `duckdb_extension/src/tqex_optimizer_hook.cpp`, `tqex_hook_status.cpp` | Whole-query engine selection, prepare/execute hooks, 73-column `tqex_hook_status()` (`physical_variant`) |
| `duckdb_extension/src/planner/` | Unified `Fragment IR` (`fragment_ir.*`), bottom-up `FragmentPushdown` (`fragment_pushdown.*`), `ExprProgramLowerer` (`expr_program_lowerer.*`), modular `native_plan_*.cpp` (zero files `> 2,500` LOC) |
| `duckdb_extension/src/runtime/` | Declarative `KernelRegistry` & `KernelSelector`, `PhysicalGpuFragment{Source,Operator}`, `table_cache_invalidation.{hpp,cpp}`, macro-table `c_abi_bridge*.cpp`, modular `exec_*.cpp`, retired legacy scan `.cpp` TUs (0 `.inc` files) |
| `duckdb_extension/src/storage/` | `CompressedStorageSource`, `AsyncIoTransport`, `DuckDBSegmentAdapter`, `ParquetDirectAdapter`, `VortexDirectAdapter` (`read_vortex`), `StorageSourceFactory` |
| `native/include/` | 9 documented pure-C ABI headers (zero LibTorch, CUDA/HIP, or DuckDB C++ objects across the ABI boundary) |
| `native/runtime/` | `gpu_codec.hip`, `scratch_arena_pool.{hpp,hip}`, device-only `duckdb_semantics.hpp`, device-TU-only `tcr_prim_compat.hpp`, `rocm_async_contains.hpp` |
| `native/tcr/`, `native/string_engine/`, `native/expr_engine/`, `native/kernels/` | Zero-LibTorch GPU engines linked exclusively into `libtqex_rocm_fast.so`: 10 TCR CUB/rocPRIM primitives + `TcrWindow`/`TcrSetOps`, String `S1..S5`, Expr `E1..E4`, GroupBy `A0..A8`, Join `J1..J6` (`join_key_codec.hpp`), multi-key GPU `Sort` |
| `native/server/` | Zero-GIL C++ multi-threaded HTTP/1.1 server (`tenzza_http_server.cpp`, `make build-server`) |
| `native/tilelang/` | 28 TileLang PrimFuncs (`tcr_fused_ops.py`), dual-backend AOT generator (`generate_kernels.py`), and kernel unit tests |
| `verification/` | 3-Level SQL Generator (`plan_fuzzer.py`, `subplan_equiv.py`), Zeller `ddmin` Minimizer (`minimizer.py`), Level-1 Forced-Variant Oracle Matrix (`harness.py`), and co-evolving `regressions/` corpus |
| `scripts/ci/`, `scripts/build/`, `scripts/evolve/`, `.agents/skills/tenzza-evolve/` | Recursive static CI guards (anti-hack, ROCm portability, TileLang codegen sync), packaging verifier (`verify_packaging.py`), and SkySynth 5-role autonomous kernel evolution skill & trusted-base verifier |
| `legacy/` | Retired pre-native Python engine prototype (archived; zero active imports) |
