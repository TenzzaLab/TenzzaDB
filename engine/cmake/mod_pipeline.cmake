# SPDX-License-Identifier: Apache-2.0
# M3.1 Cooperative CancellationToken, StreamRing, MorselScheduler & PipelineDriver module.
list(APPEND _tenzza_mod_gpu_sources
    runtime/cancellation.hip
    pipeline/stream_ring.hip
    pipeline/morsel_scheduler.hip
    pipeline/morsel_driver.hip
    pipeline/pipeline_operator.hip)
