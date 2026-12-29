# SPDX-License-Identifier: Apache-2.0
# GPU-Based Scheduler (Wave-Sliced Persistent Worker & Coalescing Host I/O Proxy).
list(APPEND _tenzza_mod_gpu_sources
    pipeline/gpu_scheduler/host_io_proxy.hip
    pipeline/gpu_scheduler/scan_agg_wave.hip
    pipeline/gpu_scheduler/sip_probe_wave.hip
    pipeline/gpu_scheduler/spill_agg_wave.hip
    pipeline/gpu_scheduler/wave_worker.hip)
