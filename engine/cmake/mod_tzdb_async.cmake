# SPDX-License-Identifier: Apache-2.0
# 4-stage zero-per-wave-sync GPU outer decompression & async streaming ring for `.tzdb`.
list(APPEND _tenzza_mod_gpu_sources
    storage/fixed_comp_tzdb_async.hip)
