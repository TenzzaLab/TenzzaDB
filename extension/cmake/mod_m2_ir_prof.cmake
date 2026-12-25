# SPDX-License-Identifier: Apache-2.0
# M2.3 Unified IR bridge (Native Arrow Nested + TransientDict) and built-in GPU EXPLAIN ANALYZE.
list(
  APPEND
  EXTENSION_SOURCES
  src/abi/nested_column_bridge.cpp
  src/plan/profile_formatter.cpp
  src/executor/explain_analyze.cpp)
