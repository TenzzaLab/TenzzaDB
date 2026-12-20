# SPDX-License-Identifier: Apache-2.0
list(APPEND _tenzza_mod_gpu_sources
    runtime/gpu_zstd.hip
    runtime/gpu_codec_decompress.hip
    runtime/gpu_codec_compress.hip)
list(APPEND _tenzza_mod_compile_defs TENZZA_HAS_GPU_CODEC=1)
