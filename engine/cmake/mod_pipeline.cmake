# SPDX-License-Identifier: Apache-2.0
# Cooperative CancellationToken, StreamRing & MorselScheduler module.
list(APPEND _tenzza_mod_gpu_sources
    runtime/cancellation.hip
    pipeline/stream_ring.hip
    pipeline/morsel_scheduler.hip)
