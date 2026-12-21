list(APPEND _tenzza_mod_gpu_sources
    expr/json_eval.hip
    expr/tzdb_zone.hip
    ops/vector/vector_distance.hip
    ops/vector/vector_ivfpq.hip)
if(_tenzza_gpu_is_rocm)
    list(APPEND _tenzza_mod_gpu_sources tilelang/generated_vector_kernels.hip)
else()
    list(APPEND _tenzza_mod_gpu_sources tilelang/generated_vector_kernels.cu)
endif()
