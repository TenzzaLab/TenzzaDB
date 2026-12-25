# SPDX-License-Identifier: Apache-2.0
list(APPEND _tenzza_mod_gpu_sources
    ops/sort/sort_topk_fast.hip
    ops/sort/sort_run_resolve.hip
    ops/sort/gpu_multi_key_sort.hip
    ops/join/join_semi_bloom.hip
    ops/join/join_skew_probe.hip)
