# SPDX-License-Identifier: Apache-2.0
list(APPEND _tenzza_mod_gpu_sources
    ops/agg/agg_string_list.hip
    ops/agg/agg_multi_quantile_mode.hip
    ops/join/join_skew_expand.hip
    ops/join/join_range_asof.hip)
