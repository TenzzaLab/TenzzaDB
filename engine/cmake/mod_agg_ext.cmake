# SPDX-License-Identifier: Apache-2.0
list(APPEND _tenzza_mod_gpu_sources
    ops/agg/grouped_agg_extended.hip
    ops/agg/agg_res_fixed_kernels.hip
    ops/agg/agg_res_fixed_host.hip
    ops/agg/agg_res_count_topn_distinct.hip)
