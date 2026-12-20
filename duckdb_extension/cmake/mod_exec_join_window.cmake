# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for F5/F6/F13 join SIP, star-join probe->agg fusion,
# scalar subquery folding & 2-stage GPU agg (`tcr_fragment_ops_join_sip.cpp`)
# and F9 bounded ROWS window / FIRST_VALUE / LAST_VALUE / QUALIFY Top-K
# (`tcr_fragment_ops_window_ext.cpp`, strict -std=c++11).

list(
  APPEND
  EXTENSION_SOURCES
  src/runtime/tcr_fragment_ops_join_sip.cpp
  src/runtime/tcr_fragment_ops_join_agg.cpp
  src/runtime/tcr_fragment_ops_window_ext.cpp)
