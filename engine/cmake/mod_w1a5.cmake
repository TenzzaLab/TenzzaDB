# SPDX-License-Identifier: Apache-2.0
list(APPEND _tenzza_mod_shared_gpu_sources
    runtime/scratch_arena_pool.hip)
list(APPEND _tenzza_mod_shared_compile_defs TENZZA_HAS_ARENA_POOL=1)
