# Roadmap

**TenzzaDB** is executing the **v2 Clean-Cut Architecture Plan (M1–M7)** to deliver a 100% general, pure-native (zero third-party tensor runtime dependencies), dual-backend (**NVIDIA CUDA + AMD ROCm**) in-process GPU analytical engine inside DuckDB 1.3.0 — followed by **M8: Native Apple Silicon Mac (Metal 4 / UMA)** support.

---

## Active v2 Clean-Cut Milestones (M1–M7)

### M1: Clean-Cut Foundation & Rebrand
- **Directory & Dependency Clean-Cut**: Consolidate repository into `engine/`, `extension/`, `python/tenzza/`, 7-pillar `verification/`, `tests/`, `scripts/`, `benchmarks/clickbench/`, and `docs/`. Delete all retired external tensor runtime TUs, legacy scan paths, dead headers, and obsolete tests; eliminate external Python tensor runtimes from `.venv`, `pyproject.toml`, `requirements.txt`, `Makefile`, CMake, and CI (isolating offline TileLang codegen under optional `CODEGEN_PYTHON`).
- **12 Pure-C11 ABI Headers**: Collapse 58 legacy headers into exactly 12 vendor-type-free `engine/include/tenzza_*.h` headers (`tenzza_storage_api.h` pure 27-slot storage vtable with 0 operator slots; 3 active resident fixed-agg fast paths relocated into `tenzza_agg_api.h`; `TENZZA_BACKEND_METAL = 3` and `uint8_t unified_memory` reserved).
- **Zero-Allowlist Maintainability**: Split all `> 2,500` LOC monoliths into semantic modules (0 `.inc` files, 0 `CR` bytes, 0 `_a`/`_b`/`_c` opaque suffixes, 0 legacy prefixes), enforce `scripts/ci/check_code_hygiene.py`, prune `tenzza_status()` to 26 active columns with dynamic `max_cpu_cores`, retain 5 active TileLang PrimFuncs (`engine/tilelang/`), compile `engine/` with 0 warnings at C++20 + C++23 canary, achieve `>= 40%` clean-build speedup, and preserve 100% byte-compatible `.tzdb` (`TZDB0001`) reading and upstream `ClickHouse/ClickBench` drop-in compatibility.

### M2: Unified IR + `MemoryArbitrator` + Built-In GPU `EXPLAIN ANALYZE`
- **`MemoryArbitrator` & `HostSpillManager`**: Replace ad-hoc VRAM ratios and `FixedCompMruFlatCache` with a single per-`DeviceContext` VRAM ledger coordinating Evictable Store Pool, per-query Active Query Pool slab reuse, and 3-tier reclamation -> Pinned Host / NVMe spill (`0` OOM on `budgets=256`, 100M 43Q Peak VRAM `<= 19.5 GiB` with 0 evictions).
- **Final `TenzzaColumnView`**: Ship `FixedComp` zero-decompress `SegmentCursor`, `VARCHAR_DICT_TRANSIENT` (zero-copy `d_row_codes` sharing + canonical `u32` fast paths wired into E1 `lift_aot`), native Arrow-style `NESTED_{LIST,STRUCT,MAP}` (lifting M1 non-reversible `DOUBLE`/`FLOAT` nested fail-closed cases to GPU + DuckDB Oracle parity), and `FIXED_VECTOR`.
- **Built-In GPU `EXPLAIN ANALYZE`**: Zero-overhead-when-off `GpuProfiler` (`engine/runtime/gpu_profiler.*`) emitting structured text + JSON per-node metrics (`gpu_kernel_ms`, `h2d_ms`, `d2h_ms`, `alloc_ms`, `sync_wait_ms`, `host_ms`, `rows_in/out`, `est_ndv/actual_ndv`, `peak_scratch_bytes`, `spill_bytes`, `rg_pruned/rg_total`, `chosen_variant`, `fallback_or_miss_reason`).

### M3: `MorselPipeline` + GPU-Aware Optimizer + Thin GPU Concurrency & Cancellation
- **`MorselPipeline` & `StreamRing`**: 1M–4M row RowGroup-aligned morsels overlapping `AsyncIo`, `H2D`, `Decode`, `Compute`, and `Spill` across 2–3 streams with adaptive whole-table resident fast path (`Morsel == FullTable` equivalence; 1B-row simulated streaming with 0 OOM).
- **`GpuPostOptimizer`, `GpuCostModel` & `DagCteCache`**: Automatically strip DuckDB CPU-only `__internal_compress_*` shells, drive hardware-grounded GPU join reordering, Star-Join `ZeroMat` detection, build-side Bloom/MinMax SIP pushdown, single-materialization `DagCteCache` for ref-count `>= 2` CTEs, and plan-scoped cross-projection CSE.
- **DuckDB 1.3.0 Protocol Reuse + ~350-LOC GPU Governance**: Reuse DuckDB native clients/protocols (`.arrow()`, Polars, ADBC) while adding `cancel_bridge` + mapped device `d_abort_flag` (`< 2 ms` cancel latency, 0 VRAM leaks, 0 sticky errors), `GpuAdmissionGate` (VRAM-aware interruptible fast/heavy lanes), and fast Pinned D2H `DataChunk` output.

### M4: High-Performance Tier-1 General Operators (100% SQL Closure)
- **EXPR 87/87 Alignment & Unicode Case**: Close remaining `bytecode_vm` and `inline_eval` opcode gaps across E3/E4/inline plus 2-pass variable-length Unicode case conversion.
- **Unified Thompson NFA Regex**: Full regex matching with `Save` capture slots and `\1..\9` replacement + SWAR literal prefiltering (removing artificial syntax-subset rejections).
- **100% Standard SQL Window**: Branch-free primitive implementations for bounded `RANGE BETWEEN` (`O(N)` two-pointer), `GROUPS`, `EXCLUDE`, `IGNORE NULLS`, and Window `FILTER (WHERE ...)`.
- **Aggregate & Join Closure**: `STRING_AGG`/`LIST_AGG`/`ARRAY_AGG` (`ORDER BY`/`DISTINCT`), multi-point `QUANTILE`/`MODE`, Sort-Merge Range Join, ASOF Join, and skew-resilient 1:N join expansion.
- **Zero-Cliff Red Line**: Verify pure Tier-1 general paths (`TENZZA_DISABLE_SPECIALIZATIONS=1`) decisively beat CPU DuckDB/ClickHouse across unseen random SQL without cliffs, alongside TPC-H 22/22 and `ddmin` regression lock-in.

### M5: Tier-2 Specializations & 4-Axis Orthogonal AOT Fusion
- **4-Axis Orthogonal Fusion**: `Source × Filter × Transform × Sink` composable device templates, 15-byte inline `ShortStrKey128`, 32-bit packed narrow fixed keys, `DECIMAL64/128` magic div/mod, and universal `TinyAlu` (`E0`) across Filter, Projection, JoinResidual, SortKey, ZeroMat, and ExtAgg.
- **Async I/O & Multi-Way Star Fusion**: Multi-column async `io_uring` + multi-stream decode overlap, multi-way Star-Join `Chained Probe -> ZeroMat`, and single-pass `L2Radix` + 64b/256b bitmask distinct + agg fusion.
- **100M Performance Targets**: 43Q Hot `<= 210 ms` (target `<= 200 ms`), Cold `<= 2.2 s`; Local 39Q `>= 20×` vs 32-thread ClickHouse; Upstream `ClickBench/random/` 30Q Hot GM `<= 16–18 ms` (`>= 10.0×` vs 32-thread ClickHouse).

### M6: Modern Lakehouse & Analytical Long Tail
- **Writable `.tzdb` Delta Mode**: Delta RowGroup Append, Delete Vector Bitmask (`UPDATE`/`DELETE`), and background compaction with snapshot isolation (preserving pure `flags=0x0` static snapshots for benchmarks).
- **Open Lakehouse + GPUDirect Storage**: Parquet, Vortex, and **Apache Iceberg** (Manifest + partition + positional/equality delete pruning) over 3-tier `lakehouse_io` (`dlopen` `libcufile.so` GDS -> `io_uring` -> `pread` auto-fallback).
- **Analytical Long Tail (100% GPU Native)**: GPU `JSON` extraction (`json_extract`, `->>`, `json_type`, `json_array_length`, `json_exists`), device-resident IANA TZDB `TIMESTAMPTZ` / DST-aware temporal functions, and offline TileLang-generated `FLOAT[D]` vector distance (`array_cosine_similarity`, `array_distance`, `array_inner_product`) + SQL-filtered Exact Top-K & IVF-PQ ANN.

### M7: Pure-C++ Dual-Backend Async JIT (`E5`) & Final 10X Certification
- **Online Pure-C++ Async JIT (`engine/expr/jit_codegen/`)**: Optional `dlopen` `libnvrtc.so` (CUDA) + `libhiprtc.so` (ROCm) whole-stage JIT with 0 ms Tier-1/2 cold fallback, 15–40 ms background compilation keyed by literal-free structural signatures into a bounded LRU cache, and `JIT == TinyAlu == VM` equivalence.
- **Full Certification**: Pass all 4 verification tiers (`verify-quick`, `verify-full`, `verify-nightly`, `verify-weekly` at `--threads 1,4,8,16`), `compute-sanitizer` (`memcheck` + `synccheck`, 0 errors), and blind unseen-workload 10X audit.

---

## Post-M7 Milestone: M8 — Apple Silicon Mac (`macOS arm64` / Metal 4 & UMA)

Building directly on the zero-cost architectural reservations established in M1–M7 (`TENZZA_BACKEND_METAL = 3`, `uint8_t unified_memory`, vendor-type-free 12-header C11 ABI, `libtenzza_engine.dylib` discovery, isolated `Primitives` boundary, and decoupled JIT IR frontend):

- **Native `metal-cpp` Backend (`libtenzza_engine.dylib`)**: Compile TenzzaDB natively on `macOS arm64` (M1 / M2 / M3 / M4) targeting Apple Metal / Metal 4 with zero external ML runtime dependencies.
- **Unified Memory Architecture (UMA) Zero-Copy**: Leverage `DeviceProfile.unified_memory == 1` inside `MemoryArbitrator` using `MTLResourceStorageModeShared` buffers so host-to-GPU and GPU-to-host copies drop to **0 ms** (`H2D/D2H = 0 ms`).
- **MSL Primitives & Online Runtime Compilation**: Implement Metal Shading Language (`MSL`) branch-free primitives (`radix_sort`, `prefix_sum`, `gather`, `reduce_by_key`) behind the `engine/runtime/primitives*` boundary and plug `MslEmitter` (`MTLDevice::newLibraryWithSource`) into M7's literal-free structural JIT frontend.
- **Hardware Verification**: Validate build, `ctest`, `verify-quick`, `verify-full`, and local Parquet/DuckDB analytical benchmarks directly on live Apple Silicon hardware (`ssh macbook-air`).

---

## Distribution & Ecosystem

- **Prebuilt Releases**: Publish prebuilt Python wheels (`pip install tenzza`) for Linux `x86_64` / `aarch64` (CUDA & ROCm) and macOS `arm64` (Metal), plus signed DuckDB Community Extension binaries (`INSTALL tenzza FROM community; LOAD tenzza;`).
- **`aarch64` Linux Hardware Verification**: Validate end-to-end build and benchmarks on ARM64 Linux GPU systems (e.g. Grace Hopper GH200).

---

## Permanent Non-Scope

To keep TenzzaDB lightweight, embeddable, and maintainable, the following remain explicitly **out of scope**:

- **Single-Node In-Process DuckDB Extension**: TenzzaDB is an embedded single-GPU DuckDB extension — not a distributed MPP cluster database.
- **No Custom Wire Protocols or Heavy Server Daemons**: Reuses DuckDB 1.3.0's native client/driver/Arrow/ADBC ecosystem instead of building custom Arrow Flight SQL, PG Wire, or multi-tenant daemons (`engine/server/tenzza_server` remains a minimal HTTP/1.1 + `/health` harness for ClickBench drop-in compatibility).
- **Zero Patches to `third_party/duckdb/`**: Extension compiles strictly against stock DuckDB v1.3.0 public headers (`-std=c++11`).
- **Zero Heavy Runtime Dependencies**: Never links external third-party tensor runtimes, Python, or TVM into `libtenzza_engine.{so,dylib}` or `tenzza.duckdb_extension`.
