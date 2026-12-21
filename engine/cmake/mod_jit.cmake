list(APPEND _tenzza_mod_host_sources
    expr/jit_codegen/structural_ir.cpp
    expr/jit_codegen/cuda_hip_emitter.cpp
    expr/jit_codegen/rtc_loader.cpp
    expr/jit_codegen/jit_cache.cpp
    expr/jit_codegen/fused_agg_jit.cpp
    expr/jit_codegen/fused_filter_jit.cpp)
list(APPEND _tenzza_mod_gpu_sources
    expr/jit_codegen/jit_api.hip
    expr/jit_codegen/fused_agg_api.hip)
cmake_language(DEFER CALL target_sources tenzza_engine PRIVATE ${_tenzza_mod_host_sources})
