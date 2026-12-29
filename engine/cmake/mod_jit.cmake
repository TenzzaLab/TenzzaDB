list(APPEND _tenzza_mod_host_sources
    expr/jit_codegen/structural_ir.cpp
    expr/jit_codegen/cuda_hip_emitter.cpp
    expr/jit_codegen/rtc_loader.cpp
    expr/jit_codegen/jit_disk_cache.cpp
    expr/jit_codegen/jit_cache.cpp
    expr/jit_codegen/stage_ir.cpp
    expr/jit_codegen/stage_cache.cpp
    expr/jit_codegen/cuda_hip_dialect.cpp
    expr/jit_codegen/stage_bricks_core.cpp
    expr/jit_codegen/stage_bricks_agg_sink.cpp
    expr/jit_codegen/stage_bricks_topk_scatter_sink.cpp
    expr/jit_codegen/stage_emitter.cpp
    expr/jit_codegen/stage_runtime.cpp
    expr/jit_codegen/fused_agg_snippets.cpp
    expr/jit_codegen/fused_agg_nkey.cpp
    expr/jit_codegen/fused_agg_jit.cpp
    expr/jit_codegen/fused_filter_jit.cpp)
list(APPEND _tenzza_mod_gpu_sources
    expr/jit_codegen/jit_api.hip
    expr/jit_codegen/stage_launch_gpu.hip
    expr/jit_codegen/fused_agg_finalize.hip
    expr/jit_codegen/fused_agg_api.hip)
cmake_language(DEFER CALL target_sources tenzza_engine PRIVATE ${_tenzza_mod_host_sources})
