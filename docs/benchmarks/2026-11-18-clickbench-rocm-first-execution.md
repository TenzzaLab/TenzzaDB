# 2026-11-18 ClickBench 10M: exact grouping and string MIN on ROCm

This is a first-execution diagnostic, not a full-scale acceptance run or a
ClickBench leaderboard result. It compares the same SQL, read-only input,
and DuckDB extension, changing only the TQEX LibTorch backend.

## Changes

- **String transforms:** row-wise HIP kernels implement the existing supported
  URL host extraction and UTF-8 length operators. They retain the existing
  SQL pattern checks and NULL semantics.
- **Compact integer grouping:** for at least 4,096 valid selected rows, the
  GPU backend uses presence flags and prefix ranks when the observed integer
  range fits in 65,536 slots and is no wider than the input. Wide or sparse
  ranges still sort. Sorted keys and inverse mappings are preserved. This
  bounded ATen path is independent of the HIP string build option.
- **Exact string grouping:** selected rows refer to existing bytes by offset
  and length. On ROCm, fingerprints nominate candidate groups, but exact
  byte equality establishes membership; differing keys in a collision bucket
  go through the exact lexical encoder. Representatives and collision buckets
  are packed as needed. A derived domain column is still materialized once.
- **Raw string MIN:** the HIP reducer publishes a winning row index per group
  using atomic compare-and-swap. It compares full unsigned bytes, orders a
  shorter matching prefix first, and keeps the earliest row for equal values.
  It compacts winners in group order and compares new and previous morsel
  winners directly. The CPU and non-HIP paths retain the ATen radix reducer;
  dictionary-backed aggregation is unchanged.

All of the new work is query-local. The code does not use query IDs, known
answers, dictionaries built by earlier queries, or retained device buffers
from another execution. The HIP paths are opt-in. Heavy skew can increase
atomic retries; the tested cases do not establish a worst-case bound.

## Build and enable

Install a ROCm toolchain and a ROCm-enabled PyTorch/LibTorch distribution
compatible with it. The HIP option requires CMake 3.21 or later and is off by
default. Build the DuckDB extension as described in [the SQL interface guide](../sql-interface.md).
On Linux, from the repository root, set the ROCm root and GPU target for the
machine (example: `gfx1100`):

```bash
ROCM_ROOT=/opt/rocm
HIP_ARCH=gfx1100
TORCH_PREFIX=$(.venv/bin/python -c 'import torch; print(torch.utils.cmake_prefix_path)')

cmake -S native -B native/build-rocm -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$TORCH_PREFIX;$ROCM_ROOT" \
  -DCMAKE_HIP_COMPILER="$ROCM_ROOT/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_ROOT" \
  -DCMAKE_HIP_ARCHITECTURES="$HIP_ARCH" \
  -DTQEX_ROCM_STRING_KERNELS=ON
cmake --build native/build-rocm --parallel 2
export TQEX_LIBTORCH_LIBRARY="$PWD/native/build-rocm/libtqex_libtorch.so"
```

Use `-DTQEX_ROCM_STRING_KERNELS=OFF` in a separate build directory for the
ordinary ATen string paths. PyTorch calls the ROCm device `cuda:0`; confirm
`torch.version.hip` and `torch.cuda.is_available()` before timing.

## Reproduce the diagnostic

Input: 10,000,000 rows from ClickBench Parquet shards 0 through 9, loaded into
a DuckDB `hits` table with the corresponding ClickBench SQL types (including
VARCHAR for the string columns). Use the same database file in both arms.
The measured host used AMD `gfx1100`, ROCm 7.2.1, a ROCm-enabled PyTorch
`2.9.1+gitff65f5b`, DuckDB 1.3.0, eight CPU threads, and a 6 GB DuckDB memory
limit. The baseline native backend is from `94d0c323aa6464d9fad365987161d37c27f42e72`.
Use the same extension for both arms, and choose the baseline or optimized
backend via `TQEX_LIBTORCH_LIBRARY` before starting each process.

```bash
.venv/bin/python -m test_workloads.TPCH.benchmark_native_vs_duckdb \
  --database "$CLICKBENCH_DB" --device cuda:0 --native-mode tqex-gpu \
  --queries 29 --warmups 0 --runs 1 --threshold 0.01 \
  --results-json "$SAMPLE_JSON"
```

Use one original query per process and alternate baseline/optimized/optimized/
baseline (ABBA). `SAMPLE_JSON` must be unique per sample. Repeat for Q28 and
Q34. Time includes SQL execution, including scan and result materialization;
generic runtime setup and correctness validation are outside the timed region.
The independent DuckDB oracle and timed CPU baseline can warm OS pages:
no OS cache flush was performed. The low threshold keeps these diagnostic
runs recordable and does not imply a win over DuckDB or an acceptance pass.

## Results

Direct comparison of the parent backend and the integrated HIP-enabled
build. Individual timings and validation fields are in the
[sample JSON](2026-11-18-clickbench-rocm-first-execution.json).

| Query | Baseline median (s) | Optimized median (s) | Latency reduction | DuckDB range (s) |
|---|---:|---:|---:|---:|
| Q28 | 1.578 | 1.404 | 11.0% | 0.068-0.070 |
| Q29 | 4.387 | 2.255 | 48.6% | 1.188-1.230 |
| Q34 | 4.292 | 3.872 | 9.8% | 0.152-0.158 |

All 12 samples passed the independent DuckDB oracle with zero DuckDB physical
children, zero CPU fallback, and no reported scan, join-result, aggregate-batch,
or GPU graph cache hits. None of these three queries beat DuckDB in this
diagnostic. The full dataset and full query matrix were not tested here.

In a separate instrumented A/B of only the batch MIN change, string MIN went
from 1.466 s to 0.077 s on Q29, while exact grouping and reservation still took
about 1.61 s. Those phase measurements used synchronization probes and are not
included in the uninstrumented timings above.

## Verification

Both HIP-on and HIP-off configurations built on the AMD host. The grouped
string MIN and string-transform suites together reported 46 passed, 2 skipped,
and 24 passed subtests for each build. Three targeted SQL tests
passed with the HIP build. The group-key suite reported 55 passed, 1 skipped,
and the same six numeric dense-ID ordering failures on the parent, HIP-on,
and HIP-off libraries. These failures predate the changes; the suite is not
claimed to be fully green. Targeted coverage includes forced fingerprint
collisions, selection, compact and wide integer ranges, NULL, empty strings,
embedded NUL, high bytes, and long shared prefixes in a skewed group.
