# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for morsel/chunked GPU execution over large (>3.75 GiB)
# VARCHAR expressions, filters, aggregates, and Top-N pipelines (strict -std=c++11).

list(
  APPEND
  EXTENSION_SOURCES
  src/runtime/tcr_chunked_varchar_ops.cpp)
