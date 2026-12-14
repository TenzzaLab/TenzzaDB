# SPDX-License-Identifier: Apache-2.0
# Single source of truth for TQEX native GPU kernel translation units.
#
# - _tqex_shared_legacy_gpu_sources:
#     Portable .hip units linked into BOTH tqex_rocm_fast and tqex_libtorch.
# - _tqex_libtorch_only_gpu_sources:
#     Portable .hip units linked ONLY into tqex_libtorch.
# - _tqex_fast_only_gpu_sources:
#     Zero-LibTorch GPU units linked ONLY into libtqex_rocm_fast.so.
#     Modular feature slices append via native/cmake/mod_*.cmake.

set(_tqex_shared_legacy_gpu_sources
    src/tqex_fast_pool.hip
    src/tqex_rocm_count_topn.hip
    src/tqex_rocm_compact_count.hip
    src/tqex_rocm_fixed_scan_reduce.hip
    src/tqex_rocm_int_distinct.hip
    src/tqex_rocm_length_avg.hip
    src/tqex_rocm_numeric_count.hip
    src/tqex_rocm_pair_stats.hip
    src/tqex_tcr_fused_api.hip
    src/tqex_tcr_string_fused_api.hip
    src/tqex_gpu_column_store.hip
    src/tqex_gpu_grouped_distinct_pair.hip
    src/tqex_gpu_string_grouped_agg.hip
    src/tqex_gpu_filtered_topn_grouped.hip
    src/tqex_gpu_grouped_multi_agg.hip
    src/tqex_gpu_fixed_comp.hip
    src/tqex_gpu_varchar_native.hip
    src/tqex_gpu_sparse_rg.hip
    src/tqex_gpu_tcr_colstore_bridge.hip
    src/tqex_gpu_tcr_resident_agg.hip
)

set(_tqex_libtorch_only_gpu_sources
    src/tqex_rocm_distinct_merge.hip
    src/tqex_rocm_grouped_int128.hip
    src/tqex_rocm_mask_count.hip
    src/tqex_rocm_selection_export.hip
    src/tqex_rocm_string_kernels.hip
)

set(_tqex_fast_only_gpu_sources "")
