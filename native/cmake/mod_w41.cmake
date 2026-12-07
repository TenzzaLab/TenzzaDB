# SPDX-License-Identifier: Apache-2.0
list(APPEND _tqex_mod_fast_gpu_sources
    kernels/grouped_agg/grouped_agg_fast_smem.hip
    kernels/grouped_agg/grouped_agg_hash_partition.hip
    kernels/grouped_agg/grouped_agg_sort_bloom_special.hip)
