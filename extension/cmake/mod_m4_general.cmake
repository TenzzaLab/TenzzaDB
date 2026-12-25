# SPDX-License-Identifier: Apache-2.0
# M4.4 Tier-1 General GPU Operators (2-Pass Unicode Case, Unified NFA Regex,
# General Standard SQL Window, STRING_AGG / LIST_AGG / Multi-QUANTILE / MODE,
# Sort-Merge Range Join J7, and ASOF Join J8). Strict -std=c++11.

list(
  APPEND
  EXTENSION_SOURCES
  src/executor/ops_m4_window.cpp
  src/executor/ops_m4_agg.cpp
  src/executor/ops_m4_join_str.cpp)
