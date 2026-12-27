# Compute Engine Owner Guidelines (`engine/`)

Subsystem contract for the native tri-platform compute engine (`engine/`). Complements root `AGENTS.md`.

---

## 1. Internal Architecture & C ABI Freeze

| Directory | Responsibility | Hard Invariants |
| --- | --- | --- |
| `engine/include/` | **12** pure-C11 ABI headers (`tenzza_*.h`) | **Frozen exact `184` `tenzza_*` exports** (`SC-01`); zero CUDA/HIP/CUB/rocPRIM/DuckDB C++ types; `TenzzaStream = void*`; compiles `-std=c11 -Wall -Wextra -Werror -Wstrict-prototypes -Wpedantic` AND `-std=c++23 -Wall -Wextra -Werror`. |
| `engine/common/` | **SSOT pure C++20 semantics & codecs** shared by CUDA, ROCm, Metal, & host (`SC-12`) | Zero CUDA/HIP intrinsics; every header compiles standalone with `g++ -std=c++20 -O2 -Wall -Wextra -Werror`; `printf_and_cast_rules.hpp <= 1,500` LOC. |
| `engine/runtime/` | `MemoryArbitrator`, `ScratchArenaPool`, `FastPool`, `gpu_compat.hpp`, `prim_compat.hpp`, codecs | **Single VRAM budget truth**; `prim_compat.hpp` device-TU-only (portable CUB + rocPRIM `DoubleBuffer` radix sorts). |
| `engine/storage/` | Resident GPU column store (`column_store_*`), `fixed_comp_*`, `varchar_native_*`, `.tzdb` (`TZDB0001`) | Store cap aligned with `MemoryArbitrator` (76%); `ScopedStoreRefPinGuard` honored; zero unpinned eviction hazards. |
| `engine/expr/`, `engine/string/`, `engine/ops/{agg,join,sort,window,setop}/` | Deterministic GPU compute kernels (`E0`–`E5`, `S1`–`S5`, `A0`–`A8`, `J1`–`J6`, Sort/TopN, Window, SetOp) | Pure execution kernels driven by explicit C ABI descriptors + live `MemoryArbitrator` headroom; zero silent heuristic route-guessing; zero dataset/column/query overfitting. |
| `engine/metal/` | Apple Silicon Metal/UMA backend (`.mm` + `.metal` shaders) | Compiles `-std=c++20 -Wall -Wextra -Werror -fobjc-arc`; exact `184` `_tenzza_*` exports; mandatory `m8::flush()` UMA fence before host/CPU reads; passes `MTL_SHADER_VALIDATION=1`. |
| `engine/tilelang/` | **8** offline TileLang PrimFuncs (`fused_ops.py`) + generated kernels | Regenerate via `CODEGEN_PYTHON` and pass `check_tilelang_codegen.py` (`--verify-codegen`). |

---

## 2. Engine Iron Laws (`[OWNER:ENGINE_KERNEL]`)

1. **Single-Source Semantics (`engine/common/`) — Zero Copy-Paste Drift**:
   - All DuckDB 1.3.0 semantic rules (`exact_avg.hpp` 80-bit `long double` division, `printf_and_cast_rules.hpp`, `unicode_case_strip_lut.hpp`, `utc_offset.hpp`, `soft_f64_i128.hpp`, `datetime_calendar.hpp`, `interval_micros.hpp`, `duckdb_semantics.hpp`, `regex_nfa_ir.hpp`) MUST be defined ONCE in `engine/common/` using `TENZZA_HD` (`engine/common/port/gpu_qualifiers.hpp`) and reused across `agg/`, `window/`, `expr/`, `string/`, `metal/`, and `extension/`.
   - Never clone helpers like `WinDivI128ByU64ToDoubleExact` or `Compute*EffectiveFreeVram` across multiple `.hip` files.
2. **Single VRAM Budget Truth (`MemoryArbitrator`) & Zero Evictions**:
   - All operator scratch budgeting MUST call one centralized `MemoryArbitrator` headroom helper in `engine/runtime/memory_arbitrator.hpp` — **zero raw `hipMemGetInfo` / `cudaMemGetInfo` bypasses** inside `engine/ops/`, `engine/expr/`, or `engine/string/`.
   - Never allocate a 3rd radix-sort copy inside `d_temp`: use `RadixSortPairsBitsDoubleBuffer` / `RadixSortKeysBitsDoubleBuffer` (`engine/runtime/prim_compat.hpp`) on all large sorts (`window_order.hip`, `grouped_agg_quantile.hpp`, `sort_*`).
   - Always guard `uint64_t` span/size arithmetic against signed/unsigned overflow and wraparound, free scratch via RAII (`ScopedDevBuf` / `StreamSyncGuard`), and never hold dead buffers across heavy sub-allocations.
3. **Pure Deterministic Kernels — No Hidden Heuristic Route Guessing**:
   - Engine C ABI entrypoints execute the explicitly requested kernel/mode cleanly. When an operator has a bounded hardware fast path (e.g., SMEM histogram or bit-parallel short-string kernel), guard it ONLY by **exact runtime bounds** (exact `dict_size`, exact measured `[min, max]` span, exact `MemoryArbitrator` headroom, exact `row_count`) with zero wasted work on fallback — never guess NDV or column distributions.
   - Respect `d_valid_bits`, `d_filter_bitmask`, `indexed_row_ids` (`-1` NULL sentinel), `row_count == 0`, `row_count == 1`, `-0.0`/`+0.0`, `NaN`/`±Inf`, `INT128_MIN`/`MAX`, and `d_lengths != nullptr` on flat string slices.
4. **GPU Memory Safety & Tri-Platform Portability**:
   - Every `__syncthreads()` / barrier MUST be block-uniform (zero warp/thread-divergent early returns before barriers — verified on BOTH CUDA and Apple Metal `MTL_SHADER_VALIDATION=1`).
   - Zero raw `cuda*` APIs, zero CUDA-only warp intrinsics (`__shfl*_sync`, `__ballot_sync`, `__syncwarp`), zero hardcoded `0xffffffffu` masks (`check_rocm_portability.py` = 0 violations).
   - Every file MUST stay `<= 2,500` LOC (soft target `<= 1,500`; split `>2,200` LOC monoliths cleanly rather than stuffing more logic into near-cap files).

---

## 3. Focused Engine Verification Gate

Run after every `engine/` change (serial GPU access via `flock /tmp/tenzza_gpu_test.lock`):

```bash
make -C engine build                                         # C++20, 0 warnings
make verify-packaging                                        # exact 184 tenzza_* exports, $ORIGIN, sm_89
make -C engine canary-cxx23                                  # C11 + C++23 ABI header gate
make lint REQUIRE_CODEGEN=0                                  # anti-hack, ROCm, hygiene, TileLang, SC-12
# SC-12 pure host C++20 check on touched common headers:
g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iengine -Iengine/include -x c++ -fsyntax-only engine/common/<subdir>/<hdr>.hpp
# Mandatory sanitizer gate on every new or modified GPU kernel:
flock /tmp/tenzza_gpu_test.lock /usr/local/cuda/bin/compute-sanitizer --tool memcheck --error-exitcode=1 <repro_cmd>
flock /tmp/tenzza_gpu_test.lock /usr/local/cuda/bin/compute-sanitizer --tool synccheck --error-exitcode=1 <repro_cmd>
```
