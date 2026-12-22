# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for E5 JIT whole-stage SIP Bloom pushdown, checked-I128
# routing, interleaved PROJ/FILTER peeling, and zero-copy TransientDict key
# output helpers (`ops_agg_e5_sip_helper.cpp`, strict -std=c++11).

list(
  APPEND
  EXTENSION_SOURCES
  src/executor/ops_agg_e5_sip_helper.cpp)
