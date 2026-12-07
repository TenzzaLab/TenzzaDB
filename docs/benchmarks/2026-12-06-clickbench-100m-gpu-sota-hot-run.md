# ClickBench 100M Official Hot Run SOTA: Waves 1-4 GPU Resident Column Store + TileLang TCR Operators

Date: 2026-12-06  
Branch: `perf/gpu-sota`  
Dataset: Official ClickBench `hits` (99,997,497 rows, 105 columns, DuckDB 1.3.0 read-only checkpointed table)  
Protocol: Exact ClickBench Hot Run (`BENCH_RESTARTABLE=yes` per-query fresh process, 3 tries/query, `Hot = min(try2, try3)`, strict 3-stage tie-aware DuckDB SQL oracle, `0` query-result cache hits, `0` CPU fallbacks, `0` DuckDB physical children, `43/43 FAST_ONLY` with zero LibTorch loaded).

## Headline Results (43 / 43 Queries, 99,997,497 Rows)

| System / Hardware | Total Hot (s) | Shifted Geomean (ms) | vs #1 Total | vs Sirius GH200 | vs Sirius H100 | Oracle / Mode |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **TQEX `tqex-gpu` (Local RTX 4090 24 GB, restart)** | **0.225 s** | **4.27 ms** | **2.30x faster** | **4.77x faster** | **6.65x faster** | 43/43 PASS, 43/43 FAST_ONLY, 0 hits |
| **TQEX `tqex-gpu` (Local RTX 4090 24 GB, persistent)** | **0.258 s** | **4.97 ms** | **2.01x faster** | **4.16x faster** | **5.81x faster** | 43/43 PASS, 43/43 FAST_ONLY, 0 OOM |
| **TQEX `tqex-gpu` (Colab A100-SXM4-80GB, restart)** | **0.308 s** | **5.56 ms** | **1.68x faster** | **3.49x faster** | **4.87x faster** | 43/43 PASS, 43/43 FAST_ONLY, 0 hits |
| ClickBench Overall #1 (`intent-gizmosql`, 192-vCPU `c8g.metal-48xl`) | 0.519 s | 8.55 ms | 1.00x | 2.07x | 2.89x | Official leaderboard ref |
| SiriusDB (`lambda-GH200`, NVIDIA GH200) | 1.075 s | 14.21 ms | 0.48x | 1.00x | 1.39x | Official leaderboard ref |
| SiriusDB (`p5.4xlarge`, NVIDIA H100) | 1.499 s | 18.78 ms | 0.35x | 0.72x | 1.00x | Official leaderboard ref |

- **Per-query win rate (RTX 4090 restart)**: faster than ClickBench #1 on **36/43** queries and faster than SiriusDB GH200 on **41/43** queries.
- **Per-query win rate (Colab A100-80GB restart)**: faster than ClickBench #1 on **27/43** queries and faster than SiriusDB GH200 on **34/43** queries.

## Architecture Summary (General-Purpose & AMD ROCm Portable)

1. **AOT TileLang Fused TCR Kernels (`25` total, CUDA `.cu` + AMD ROCm HIP `.hip`)**: Generated from `native/tilelang/tcr_fused_ops.py` with zero runtime Python/TVM/TileLang dependency in C++, including resident dictionary counting (`tcr_res_dict_count_u32`), 256-entry Boyer-Moore-Horspool dictionary matching (`tcr_res_dict_contains_bits`, `tcr_res_dict_bitmask_count`), and coalesced run-length fused length-average (`tcr_res_dense_len_avg_i32`).
2. **Zero-Copy Streaming GPU Global Dictionary Column Store (`COL_VARCHAR_DICT` + `COL_FIXED` + 64K-row ZoneMaps)**: `native/src/tqex_gpu_column_store.hip` + `duckdb_extension/src/tqex/execution/gpu_column_store_loader.inc` stream DuckDB persistent dictionary/FSST segments directly onto the GPU into lock-free, spin-free, LRU-managed VRAM columns with zero query-result caching.
3. **Wave 1–4 Coarse-Grained Resident GPU TCR Operators**:
   - **Wave 1** (`tqex_gpu_column_store.hip`): Resident fixed reductions/min-max, distinct, contains-count, L2-resident 32 MiB upper-bound frequency sketch (`ResFixedCountTopN`), fused length-avg (`ResFixedLenAvgTopN`), SWAR host-extract + SMEM-combining key agg (`ResStringKeyAgg`), and global-dict string count Top-N.
   - **Wave 2** (`tqex_gpu_res_wave2.hip`): L2-cache-budgeted inline-value grouped distinct (`ResFixedGroupedDistinctI64`, querying runtime `hipDeviceAttributeL2CacheSize`) and Cascaded 2-Level L2-Resident Blocked 64-bit Bloom + Spin-Free Pair Heavy-Hitter (`ResPairHeavyAgg`).
   - **Wave 3** (`tqex_gpu_res_wave3.hip`): L2 Heavy-Prefix Upper-Bound Sketch + witness-guided exact composite string Top-N (`ResCompositeStrCountTopN`), global-dict grouped distinct (`ResStrDistinctGroupAgg`), and sparse-first substring grouped agg (`ResContainsGroupedAgg`).
   - **Wave 4** (`tqex_gpu_res_wave4.hip`): ZoneMap-pruned point select (`ResPointSelectI64`), ZoneMap-guided progressive wave Top-N & byte0-histogram string Top-N (`ResFilteredTopN`), and ZoneMap-pruned selective grouped Top-N with `CASE WHEN`, `DATE_TRUNC('minute', ...)`, and `OFFSET` (`ResSelectiveGroupedTopN`).
4. **AMD ROCm Portability & Memory Safety Verification**:
   - 14/14 native GPU header/HIP files passed static AMD ROCm portability audit (zero raw `cuda*` APIs, zero `__shfl_*_sync`/ballot/warp32 assumptions, zero spin-waits, explicit `unsigned long long` atomic casts, wave32/wave64 safe).
   - All 9 TileLang & Waves 1–4 `GpuColumnStoreAPI` unit tests (`native/tilelang/test_tcr_fused_ops.py`), all 31 native LibTorch C API suites (`make -C native test`), C++23 canary build (`make -C native canary-cxx23`, 78/78 targets), and DuckDB bridge tests passed.
   - Fixed a latent use-after-unpin lifetime bug in `FetchLateMaterializedRows` (`physical_tqex_execution.cpp`) by pinning `ColumnFetchState` inside `Part` and deep-copying fetched chunks via `VectorOperations::Copy` before unpinning.

## Per-Query Hot Run Comparison (Milliseconds)

| QID | TQEX RTX 4090 (ms) | TQEX A100-80GB (ms) | ClickBench #1 (ms) | Sirius GH200 (ms) | Sirius H100 (ms) | RTX 4090 vs #1 | A100 vs GH200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q01 | 0.36 | 0.67 | 0.0 | 1.0 | 0.0 | n/a | 1.49x |
| Q02 | 0.64 | 1.27 | 1.0 | 1.0 | 2.0 | 1.56x | 0.79x |
| Q03 | 1.01 | 1.59 | 2.0 | 2.0 | 2.0 | 1.99x | 1.26x |
| Q04 | 1.32 | 1.37 | 2.0 | 2.0 | 2.0 | 1.52x | 1.46x |
| Q05 | 8.46 | 9.00 | 9.0 | 5.0 | 9.0 | 1.06x | 0.56x |
| Q06 | 0.73 | 1.77 | 5.0 | 8.0 | 19.0 | 6.81x | 4.53x |
| Q07 | 0.46 | 1.00 | 0.0 | 2.0 | 1.0 | n/a | 2.01x |
| Q08 | 0.88 | 1.68 | 2.0 | 2.0 | 3.0 | 2.26x | 1.19x |
| Q09 | 29.10 | 39.88 | 17.0 | 10.0 | 18.0 | 0.58x | 0.25x |
| Q10 | 21.65 | 39.91 | 27.0 | 92.0 | 140.0 | 1.25x | 2.31x |
| Q11 | 1.60 | 3.18 | 10.0 | 3.0 | 4.0 | 6.25x | 0.94x |
| Q12 | 1.76 | 6.00 | 10.0 | 4.0 | 5.0 | 5.69x | 0.67x |
| Q13 | 1.68 | 2.10 | 8.0 | 13.0 | 16.0 | 4.78x | 6.20x |
| Q14 | 5.18 | 3.96 | 32.0 | 17.0 | 24.0 | 6.18x | 4.29x |
| Q15 | 4.46 | 3.95 | 10.0 | 14.0 | 17.0 | 2.24x | 3.54x |
| Q16 | 4.68 | 6.68 | 12.0 | 11.0 | 14.0 | 2.56x | 1.65x |
| Q17 | 4.45 | 5.61 | 19.0 | 26.0 | 31.0 | 4.27x | 4.63x |
| Q18 | 1.65 | 2.77 | 2.0 | 23.0 | 29.0 | 1.21x | 8.29x |
| Q19 | 5.52 | 8.04 | 35.0 | 44.0 | 51.0 | 6.34x | 5.47x |
| Q20 | 1.10 | 1.29 | 1.0 | 2.0 | 2.0 | 0.90x | 1.55x |
| Q21 | 12.38 | 7.16 | 4.0 | 39.0 | 40.0 | 0.32x | 5.45x |
| Q22 | 3.04 | 3.75 | 7.0 | 12.0 | 43.0 | 2.30x | 3.20x |
| Q23 | 3.47 | 4.02 | 10.0 | 23.0 | 90.0 | 2.89x | 5.73x |
| Q24 | 4.52 | 9.23 | 6.0 | 61.0 | 64.0 | 1.33x | 6.61x |
| Q25 | 2.38 | 2.19 | 3.0 | 7.0 | 7.0 | 1.26x | 3.20x |
| Q26 | 5.97 | 4.02 | 3.0 | 8.0 | 8.0 | 0.50x | 1.99x |
| Q27 | 2.24 | 2.29 | 4.0 | 7.0 | 7.0 | 1.78x | 3.06x |
| Q28 | 1.92 | 3.16 | 9.0 | 132.0 | 151.0 | 4.70x | 41.79x |
| Q29 | 26.50 | 40.20 | 118.0 | 240.0 | 286.0 | 4.45x | 5.97x |
| Q30 | 3.64 | 9.39 | 4.0 | 33.0 | 38.0 | 1.10x | 3.51x |
| Q31 | 5.05 | 4.81 | 12.0 | 8.0 | 13.0 | 2.37x | 1.66x |
| Q32 | 3.17 | 3.55 | 13.0 | 12.0 | 21.0 | 4.10x | 3.38x |
| Q33 | 23.56 | 27.90 | 45.0 | 61.0 | 124.0 | 1.91x | 2.19x |
| Q34 | 5.35 | 7.75 | 20.0 | 52.0 | 80.0 | 3.74x | 6.71x |
| Q35 | 5.54 | 7.81 | 20.0 | 55.0 | 85.0 | 3.61x | 7.04x |
| Q36 | 3.73 | 6.26 | 11.0 | 17.0 | 25.0 | 2.95x | 2.72x |
| Q37 | 1.89 | 2.32 | 4.0 | 4.0 | 5.0 | 2.11x | 1.72x |
| Q38 | 2.48 | 3.56 | 3.0 | 4.0 | 4.0 | 1.21x | 1.12x |
| Q39 | 2.54 | 3.18 | 3.0 | 3.0 | 3.0 | 1.18x | 0.94x |
| Q40 | 3.37 | 3.51 | 8.0 | 7.0 | 7.0 | 2.38x | 1.99x |
| Q41 | 2.19 | 3.59 | 2.0 | 3.0 | 3.0 | 0.91x | 0.84x |
| Q42 | 2.63 | 4.53 | 3.0 | 3.0 | 3.0 | 1.14x | 0.66x |
| Q43 | 1.19 | 2.19 | 3.0 | 2.0 | 3.0 | 2.53x | 0.91x |
| **TOTAL (s)** | **0.225 s** | **0.308 s** | **0.519 s** | **1.075 s** | **1.499 s** | **2.30x** | **3.49x** |
| **Geomean+10 (ms)** | **4.27 ms** | **5.56 ms** | **8.55 ms** | **14.21 ms** | **18.78 ms** | **2.00x** | **2.55x** |

Machine-readable artifact: [2026-12-06-clickbench-100m-gpu-sota-hot-run.json](2026-12-06-clickbench-100m-gpu-sota-hot-run.json).

