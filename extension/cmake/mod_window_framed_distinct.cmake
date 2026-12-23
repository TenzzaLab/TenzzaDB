# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for framed/cumulative/sliding GPU window DISTINCT,
# extended window aggregates, and calendar-month/wide-DECIMAL RANGE windows
# (`ops_window_frame_bounds.cpp`, `ops_window_framed_distinct.cpp`, strict -std=c++11).

list(
  APPEND
  EXTENSION_SOURCES
  src/executor/ops_window_frame_bounds.cpp
  src/executor/ops_window_framed_distinct.cpp)
