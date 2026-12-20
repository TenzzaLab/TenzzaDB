# SPDX-License-Identifier: Apache-2.0
list(APPEND _tenzza_mod_gpu_sources
    ops/join/join_partitioned_j3.hip
    ops/join/join_probe_fast_grouped.hip
    ops/join/join_probe_fast_ungrouped.hip
    ops/join/join_probe_core.hip
    ops/join/join_build_core.hip)
