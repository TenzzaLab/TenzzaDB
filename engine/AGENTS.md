# Compute Engine Owner Guidelines (`engine/`)

Subsystem contract for the native tri-platform compute engine (`engine/`). Complements root `AGENTS.md`.

---

## 1. Internal Architecture & C ABI Freeze

| Directory | Responsibility | Hard Invariants |
| --- | --- | --- |
| `engine/include/` | **12** pure-C11 ABI headers (`tenzza_*.h`) | **Exact `199` `tenzza_*` exports** (`SC-01`, incl. 8 `tenzza_gpu_scheduler_*` exports, `tenzza_device_wrap_host_uma`, 3 Stream-While-Populate `tenzza_storage_*_rg_*` exports, and 3 StageIR `tenzza_stage_exec_*` exports), exact **27** `TenzzaColumnStoreAPI` slots, and additive `.tzdb` vNext Sub-Page wire flags/structs (`TZDB_FOOTER_FLAG_SUBPAGE_INDEX = 16u`, 6 `TzdbSubPageLayoutKind`s `0..5`); zero CUDA/HIP/CUB/rocPRIM/DuckDB C++ types; `TenzzaStream = void*`; compiles `-std=c11 -Wall -Wextra -Werror -Wstrict-prototypes -Wpedantic` AND `-std=c++23 -Wall -Wextra -Werror`. |
| `engine/common/` | **SSOT pure C++20 semantics & codecs** shared by CUDA, ROCm, Metal, & host (`SC-12`) | Zero CUDA/HIP intrinsics; every header compiles standalone with `g++ -std=c++20 -O2 -Wall -Wextra -Werror`; `printf_and_cast_rules.hpp <= 1,500` LOC. |
| `engine/runtime/` | `MemoryArbitrator`, `ScratchArenaPool`, `FastPool`, `stream_scoped_buf.hpp`, `gpu_compat.hpp`, `prim_compat.hpp`, codecs | **Single VRAM budget truth**; `gpu_compat.hpp` owns portable CUDA/ROCm system-scope atomics (`tenzza_sys_atomic_*`, `tenzza_sys_threadfence`); `stream_scoped_buf.hpp` owns all RAII device-buffer guards (`SC-02`); `prim_compat.hpp` device-TU-only (portable CUB + rocPRIM `DoubleBuffer` radix sorts). |
| `engine/pipeline/gpu_scheduler/` | Wave-Sliced Persistent Worker (`wave_worker.hip`, `scan_agg_wave.hip`, `sip_probe_wave.hip`, `spill_agg_wave.hip`), 64B Mapped SQ/CQ Ring (`ring_protocol.hpp`), Coalescing Host Proxy (`host_io_proxy.{hpp,hip}`), `.tzdb` Sub-Page decoders (`subpage_decode.hpp`) | **0 idle GPU VRAM** at `create()`; transient `DeviceChunkTable` slabs leased per `exec_*` from `MemoryArbitrator` via `StreamScopedDeviceBuf` (`query_live_bytes == 0` post-query); `io_uring` `O_DIRECT` (+ `EINVAL` buffered retry) / `pread` / optional GDS; fail-fast mapped `host_abort_flag` + `CancellationToken` polling (`< 2 ms`); zero stream-0 syncs / `thread_local` (`SC-18c`); zero custom `*Guard`/`*DevBuf` types (`SC-02`); `subpage_decode.hpp` uses `.hpp` (never `.cuh`). |
| `engine/storage/` | Resident GPU column store (`column_store_*`), `fixed_comp_*`, `varchar_native_*`, `.tzdb` (`TZDB0001`) | Store cap aligned with `MemoryArbitrator` (76%); `ScopedStoreRefPinGuard` honored; zero unpinned eviction hazards. |
| `engine/expr/`, `engine/string/`, `engine/ops/{agg,join,sort,window,setop}/` | Deterministic GPU compute kernels (`E0`–`E5`, `S1`–`S5`, `A0`–`A8`, `J1`–`J6`, Sort/TopN, Window, SetOp) | Pure execution kernels driven by explicit C ABI descriptors + live `MemoryArbitrator` headroom; zero silent heuristic route-guessing; zero dataset/column/query overfitting. |
| `engine/metal/` | Apple Silicon Metal/UMA backend (`.mm` + `.metal` shaders, incl. `metal_gpu_scheduler.mm`) | Compiles `-std=c++20 -Wall -Wextra -Werror -fobjc-arc`; exact **`199`** `_tenzza_*` exports (incl. all 8 `tenzza_gpu_scheduler_*` exports, `tenzza_device_wrap_host_uma`, 3 `tenzza_storage_*_rg_*` exports, and 3 `tenzza_stage_exec_*` exports); mandatory `m8::flush()` UMA fence before host/CPU reads; zero CUDA/HIP/Linux includes; passes `MTL_SHADER_VALIDATION=1`. |
| `engine/tilelang/` | **5** active offline TileLang PrimFuncs (`fused_ops.py`) + vector PrimFuncs (`vector_ops.py`) + generated kernels | Regenerate via `CODEGEN_PYTHON` and pass `check_tilelang_codegen.py` (`--verify-codegen`). |

---

## 2. Engine Iron Laws (`[OWNER:ENGINE_KERNEL]`)

1. **Single-Source Semantics (`engine/common/`) — Zero Copy-Paste Drift**:
   - All DuckDB 1.3.0 semantic rules (`exact_avg.hpp` 80-bit `long double` division, `printf_and_cast_rules.hpp`, `unicode_case_strip_lut.hpp`, `utc_offset.hpp`, `soft_f64_i128.hpp`, `datetime_calendar.hpp`, `interval_micros.hpp`, `duckdb_semantics.hpp`, `regex_nfa_ir.hpp`) MUST be defined ONCE in `engine/common/` using `TENZZA_HD` (`engine/common/port/gpu_qualifiers.hpp`) and reused across `agg/`, `window/`, `expr/`, `string/`, `metal/`, and `extension/`.
   - Never clone helpers like `WinDivI128ByU64ToDoubleExact` or `Compute*EffectiveFreeVram` across multiple `.hip` files.
2. **Single VRAM Budget Truth (`MemoryArbitrator`) & Zero Evictions**:
   - All operator scratch budgeting MUST call one centralized `MemoryArbitrator` headroom helper in `engine/runtime/memory_arbitrator.hpp` — **zero raw `hipMemGetInfo` / `cudaMemGetInfo` bypasses** inside `engine/ops/`, `engine/expr/`, or `engine/string/`.
   - Never allocate a 3rd radix-sort copy inside `d_temp`: use `RadixSortPairsBitsDoubleBuffer` / `RadixSortKeysBitsDoubleBuffer` (`engine/runtime/prim_compat.hpp`) on all large sorts (`window_order.hip`, `grouped_agg_quantile.hpp`, `sort_*`).
   - Always guard `uint64_t` span/size arithmetic against signed/unsigned overflow and wraparound, free scratch via centralized RAII (`StreamScopedDeviceBuf` / `StreamSyncGuard` / `ScopedFenceDeviceGuard` in `engine/runtime/stream_scoped_buf.hpp` — zero duplicate `*Guard`/`*DevBuf` helper types under `SC-02`), and never hold dead buffers across heavy sub-allocations.
   - `GpuScheduler` handles (`engine/pipeline/gpu_scheduler/`) MUST allocate `0` bytes of idle VRAM at `tenzza_gpu_scheduler_create()`, lease strictly transient `MemoryArbitrator` slabs per `exec_*`, release 100% of VRAM before returning (`query_live_bytes == 0`), and propagate Host Proxy I/O errors or cancellations immediately via mapped `host_abort_flag` so active waves exit in `< 1 ms` with zero TDR hangs.
3. **Pure Deterministic Kernels — No Hidden Heuristic Route Guessing**:
   - Engine C ABI entrypoints execute the explicitly requested kernel/mode cleanly. When an operator has a bounded hardware fast path (e.g., SMEM histogram or bit-parallel short-string kernel), guard it ONLY by **exact runtime bounds** (exact `dict_size`, exact measured `[min, max]` span, exact `MemoryArbitrator` headroom, exact `row_count`) with zero wasted work on fallback — never guess NDV or column distributions.
   - Respect `d_valid_bits`, `d_filter_bitmask`, `indexed_row_ids` (`-1` NULL sentinel), `row_count == 0`, `row_count == 1`, `-0.0`/`+0.0`, `NaN`/`±Inf`, `INT128_MIN`/`MAX`, and `d_lengths != nullptr` on flat string slices.
4. **GPU Memory Safety & Tri-Platform Portability**:
   - Every `__syncthreads()` / barrier MUST be block-uniform (zero warp/thread-divergent early returns before barriers — verified on BOTH CUDA and Apple Metal `MTL_SHADER_VALIDATION=1`).
   - Zero raw `cuda*` APIs, zero CUDA-only warp intrinsics (`__shfl*_sync`, `__ballot_sync`, `__syncwarp`), zero hardcoded `0xffffffffu` masks (`check_rocm_portability.py` = 0 violations), and zero stream-0 syncs or `thread_local` mutable statics in `engine/pipeline/**` (`SC-18c`). All CUDA/ROCm system-scope atomic shims belong strictly in `engine/runtime/gpu_compat.hpp`.
   - Every file MUST stay `<= 2,500` LOC (soft target `<= 1,500`; split `>2,200` LOC monoliths cleanly rather than stuffing more logic into near-cap files). Never write banned anti-hack tokens (including sprint-numbered wave phrases — write `"time-sliced waves"`, `"wave_idx"`, `"1-5 ms per wave"`).

---

## 3. Focused Engine Verification Gate

Run after every `engine/` change (serial GPU access via `flock /tmp/tenzza_gpu_test.lock`):

```bash
make -C engine build                                         # C++20, 0 warnings
make verify-packaging                                        # exact 199 tenzza_* exports, $ORIGIN, sm_89
make -C engine canary-cxx23                                  # C11 + C++23 ABI header gate
make lint REQUIRE_CODEGEN=0                                  # anti-hack, ROCm, hygiene, TileLang, SC-01..SC-19d
# SC-12 pure host C++20 check on touched common headers:
g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iengine -Iengine/include -x c++ -fsyntax-only engine/common/<subdir>/<hdr>.hpp
# Mandatory sanitizer gate on every new or modified GPU kernel (incl. GpuScheduler):
flock /tmp/tenzza_gpu_test.lock /usr/local/cuda/bin/compute-sanitizer --tool memcheck --error-exitcode=1 <repro_cmd>
flock /tmp/tenzza_gpu_test.lock /usr/local/cuda/bin/compute-sanitizer --tool synccheck --error-exitcode=1 <repro_cmd>
```
