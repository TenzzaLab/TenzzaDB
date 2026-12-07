# SPDX-License-Identifier: Apache-2.0
list(APPEND _tqex_mod_fast_gpu_sources
    kernels/hash_join/join_semi_bloom_skew.hip
    kernels/sort_topn/gpu_multi_key_sort.hip)
