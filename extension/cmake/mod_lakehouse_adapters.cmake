# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for local file metadata LRU cache, Parquet Page Index /
# Split-Block Bloom skip index, and multi-file/hive/union Parquet adapter.

list(
  APPEND
  EXTENSION_SOURCES
  src/storage/local_file_metadata_cache.cpp
  src/storage/parquet_skip_index.cpp
  src/storage/parquet_multi_file_adapter.cpp)
