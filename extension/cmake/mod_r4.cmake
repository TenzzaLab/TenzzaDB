# SPDX-License-Identifier: Apache-2.0
# Incremental per-table GPU cache invalidation & OOM eviction bridge.

list(APPEND EXTENSION_SOURCES
    src/executor/table_cache_invalidation.cpp
)
