# SPDX-License-Identifier: Apache-2.0
# Core native GPU kernel translation units for libtenzza_engine.{so,dylib}.
# Modular feature slices append via engine/cmake/mod_*.cmake.

set(_tenzza_core_gpu_sources
    runtime/device_probe.hip
    runtime/fast_pool.hip
)
