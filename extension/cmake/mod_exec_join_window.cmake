# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for join SIP (`ops_join_sip.cpp`)
# and bounded ROWS window / FIRST_VALUE / LAST_VALUE / QUALIFY Top-K
# (`ops_window_ext.cpp`, strict -std=c++11).

list(
  APPEND
  EXTENSION_SOURCES
  src/executor/ops_join_sip.cpp
  src/executor/ops_window_ext.cpp)
