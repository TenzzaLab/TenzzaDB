# SPDX-License-Identifier: Apache-2.0
# Standalone C++11 GPU column store loader translation units (fixed + varchar).

list(
  APPEND
  EXTENSION_SOURCES
  src/storage/gpu_column_store_loader_fixed.cpp
  src/storage/gpu_column_store_loader_varchar.cpp)
