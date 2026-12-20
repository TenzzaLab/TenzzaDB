# SPDX-License-Identifier: Apache-2.0
list(APPEND _tenzza_mod_gpu_sources
    ops/agg/agg_fast16_a4.hip
    ops/agg/agg_tiny_alu_a4.hip
    ops/agg/agg_tiny_alu_a0.hip
    ops/agg/agg_fast16_a0.hip
    ops/agg/agg_distinct_tiers.hip
    ops/agg/agg_distinct_localdict.hip
    ops/agg/agg_distinct_partitioned.hip
    ops/agg/agg_dispatch_tiny_alu.hip
    ops/agg/agg_global_hash_a4.hip
    ops/agg/agg_fused_spill_a2_a4.hip
    ops/agg/agg_radix_partition_a5.hip
    ops/agg/agg_bloom_topk.hip
    ops/agg/agg_bloom_topk_localdict.hip
    ops/agg/agg_bloom_topk_distinct.hip
    ops/agg/agg_ungrouped_a0.hip
    ops/agg/agg_smem_direct_a1_a2.hip
    ops/agg/agg_rle_local_dict_a3.hip
    ops/agg/agg_sort_radix257.hip
    ops/agg/agg_unordered_limit.hip
    ops/agg/agg_local_hash_agg.hip
    ops/agg/agg_bloom_cms.hip
    ops/agg/agg_bloom_filter.hip)
