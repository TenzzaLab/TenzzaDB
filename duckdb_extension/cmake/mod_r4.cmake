# SPDX-License-Identifier: Apache-2.0
# Run 4 (Extension-Native Production Hardening):
# Incremental per-table GPU cache invalidation & OOM eviction bridge.

list(APPEND EXTENSION_SOURCES
    src/runtime/table_cache_invalidation.cpp
)
