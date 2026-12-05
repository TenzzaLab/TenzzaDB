# ClickBench Full 100M Hot Run — TileLang Fused TCR GPU Operators

December 5, 2026. Branch `perf/gpu-sota`. Full ClickBench `hits` table (`99,997,497` rows), DuckDB `1.3.0`, `--hot-run --hot-cache-reset database` (3 fresh independent processes per query and engine; Hot Run = `min(attempt2, attempt3)`), DuckDB capped at 8 CPU threads and 6 GB memory limit.

## Summary

| Platform | Hardware | TQEX GPU Total (43Q) | DuckDB CPU Total (43Q) | Total Speedup | Query Wins | Shifted Geomean Ratio (10ms) | Oracle / Fallbacks / Children |
|---|---|---:|---:|---:|---:|---:|---|
| Local WSL2 | RTX 4090 24GB (SM 8.9) + i9-13900KF, CUDA 13.1 | **9.156 s** | 26.138 s | **2.85x** | 32/43 | 0.6346 | 43/43 PASS, 0, 0 |
| Cloud Colab | NVIDIA A100-SXM4-40GB (SM 8.0) + Xeon 2.20 GHz (12 vCPU, 83 GiB RAM), CUDA 13.0 | **15.339 s** | 67.649 s | **4.41x** | 36/43 | 0.4513 | 43/43 PASS, 0, 0 |

Note on hardware comparison: Colab's 2.20 GHz Xeon host CPU runs DuckDB CPU 2.59x slower than the local 5.8 GHz i9-13900KF (`67.649s` vs `26.138s`), which also raises fresh-process DuckDB `BufferManager::Pin` + checksum cost on wide VARCHAR columns (`URL`/`Title`). Offloading FSST decompression, substring matching, host extraction, hashing, and lock-free Top-N grouping to the A100 yields **4.41x** total speedup (`36/43` wins, all 7 remaining queries within 1.3–3.9 ms of DuckDB).

## Architecture & AMD ROCm Portability

- **15 coarse-grained reusable TileLang fused TCR GPU operators** (`native/tilelang/tcr_fused_ops.py`) AOT-lowered (`native/tilelang/generate_kernels.py`) to both CUDA (`native/src/tqex_tl_tcr_generated_cuda.cu`) and AMD ROCm HIP (`native/src/tqex_tl_tcr_generated_hip.hip`), with zero runtime Python/TVM/TileLang dependency in C++ builds.
- **Zero-CPU-decompression compressed VARCHAR streaming** (`duckdb_extension/src/tqex/execution/packed_varchar_reader.inc`): general-purpose DuckDB 1.3.0 persistent `COMPRESSION_DICTIONARY` (weighted dedup) and `COMPRESSION_FSST` (raw symbol-table + compressed payload streaming to GPU shared-memory FSST TileLang kernels), with seamless `RowGroup::Scan` fallback for uncompressed/transient/roaring row groups.
- **AMD ROCm portability**: all TileLang kernels, portable block prefix-sum (`BlockScanU32Kernel`/`FinishScanU32Kernel`), and lock-free 16B-slot `StrCountInsertKernel` use zero warp-size-32 assumptions, zero CUB/rocPRIM dependencies in `libtqex_rocm_fast.so`, explicit `unsigned long long` atomic casts, and passed static ROCm portability audit + C++23 canary build.
- **General-purpose guarantee**: zero query-ID, SQL-string, table/column-name, or benchmark-literal hardcoding.

## Per-Query Full 100M Hot Run Results (ms)

| Q | RTX 4090 TQEX | RTX 4090 DuckDB | RTX 4090 Speedup | A100 TQEX | A100 DuckDB | A100 Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Q01 | 11.6 | 11.8 | 1.02x | 25.9 | 26.3 | 1.01x |
| Q02 | 55.3 | 46.6 | 0.84x | 75.0 | 75.6 | 1.01x |
| Q03 | 110.0 | 67.6 | 0.61x | 154.3 | 151.5 | 0.98x |
| Q04 | 91.1 | 71.6 | 0.79x | 143.2 | 156.4 | 1.09x |
| Q05 | 123.7 | 294.7 | 2.38x | 139.0 | 864.0 | 6.22x |
| Q06 | 142.4 | 381.7 | 2.68x | 217.9 | 1026.6 | 4.71x |
| Q07 | 11.2 | 34.6 | 3.08x | 26.4 | 70.2 | 2.66x |
| Q08 | 54.0 | 45.6 | 0.84x | 78.6 | 75.3 | 0.96x |
| Q09 | 161.3 | 361.4 | 2.24x | 238.5 | 1063.6 | 4.46x |
| Q10 | 276.8 | 480.0 | 1.73x | 417.6 | 1451.6 | 3.48x |
| Q11 | 114.8 | 141.6 | 1.23x | 198.1 | 356.7 | 1.80x |
| Q12 | 112.8 | 162.7 | 1.44x | 231.3 | 401.0 | 1.73x |
| Q13 | 129.3 | 358.5 | 2.77x | 176.8 | 900.8 | 5.10x |
| Q14 | 234.7 | 630.9 | 2.69x | 455.0 | 1540.4 | 3.39x |
| Q15 | 375.8 | 374.4 | 1.00x | 492.1 | 999.0 | 2.03x |
| Q16 | 102.6 | 311.3 | 3.03x | 169.1 | 902.4 | 5.34x |
| Q17 | 493.4 | 771.4 | 1.56x | 675.8 | 2047.2 | 3.03x |
| Q18 | 52.3 | 576.6 | 11.03x | 110.3 | 1629.0 | 14.78x |
| Q19 | 597.8 | 1399.6 | 2.34x | 919.9 | 3712.9 | 4.04x |
| Q20 | 37.4 | 37.3 | 1.00x | 73.0 | 69.1 | 0.95x |
| Q21 | 582.2 | 770.7 | 1.32x | 1002.1 | 1941.7 | 1.94x |
| Q22 | 527.9 | 783.8 | 1.48x | 1105.0 | 1845.7 | 1.67x |
| Q23 | 556.0 | 1168.1 | 2.10x | 1115.3 | 2779.7 | 2.49x |
| Q24 | 95.5 | 178.0 | 1.86x | 172.3 | 372.1 | 2.16x |
| Q25 | 38.3 | 54.1 | 1.41x | 67.6 | 118.7 | 1.76x |
| Q26 | 146.1 | 35.9 | 0.25x | 345.6 | 371.3 | 1.07x |
| Q27 | 33.6 | 47.6 | 1.42x | 66.1 | 122.0 | 1.84x |
| Q28 | 533.7 | 631.4 | 1.18x | 1234.2 | 1536.8 | 1.25x |
| Q29 | 541.2 | 7817.7 | 14.45x | 734.6 | 22962.7 | 31.26x |
| Q30 | 78.2 | 48.8 | 0.62x | 108.2 | 109.9 | 1.02x |
| Q31 | 263.3 | 396.6 | 1.51x | 604.0 | 1031.1 | 1.71x |
| Q32 | 319.4 | 516.2 | 1.62x | 723.2 | 1311.8 | 1.81x |
| Q33 | 373.8 | 2336.5 | 6.25x | 462.0 | 5539.6 | 11.99x |
| Q34 | 716.5 | 2089.7 | 2.92x | 979.2 | 4113.1 | 4.20x |
| Q35 | 701.7 | 2050.0 | 2.92x | 983.5 | 4331.8 | 4.40x |
| Q36 | 99.9 | 402.9 | 4.03x | 150.1 | 1155.2 | 7.70x |
| Q37 | 44.3 | 36.9 | 0.83x | 83.3 | 85.0 | 1.02x |
| Q38 | 36.7 | 31.5 | 0.86x | 53.8 | 52.5 | 0.98x |
| Q39 | 32.5 | 30.9 | 0.95x | 58.6 | 56.3 | 0.96x |
| Q40 | 56.8 | 58.9 | 1.04x | 110.7 | 136.5 | 1.23x |
| Q41 | 30.5 | 31.2 | 1.02x | 52.3 | 52.4 | 1.00x |
| Q42 | 30.2 | 31.2 | 1.03x | 54.6 | 52.0 | 0.95x |
| Q43 | 29.0 | 29.3 | 1.01x | 54.8 | 51.8 | 0.94x |
| **Total (s)** | **9.156 s** | **26.138 s** | **2.85x** | **15.339 s** | **67.649 s** | **4.41x** |

## Validation Gates

- `native/tilelang/test_tcr_fused_ops.py`: all Wave 1–5 TileLang TCR operator tests passed on both RTX 4090 (SM 8.9) and Colab A100 (SM 8.0).
- `pytest -q test/test_sql_cli.py test/test_duckdb_tqex_bridge.py test_workloads/TPCH/test_duckdb_execution_modes.py`: 61 passed, 12 subtests passed.
- `make -C native test`: 495 unittests OK (9 skipped) + 344 prepared C API pytests passed.
- `make -C native canary-cxx23`: 70/70 targets compiled cleanly.
- ClickBench 1M warm-residency & 10M 43-query regression checks: 43/43 exact DuckDB oracle match, 0 fallbacks, 0 DuckDB physical children.
