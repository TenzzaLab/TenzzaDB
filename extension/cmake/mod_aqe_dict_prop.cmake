# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for join-side runtime breaker AQE, live SIP Bloom scan
# pushdown, and cross-operator dictionary-as-integer propagation (strict -std=c++11).

list(
  APPEND
  EXTENSION_SOURCES
  src/executor/join_runtime_aqe.cpp
  src/executor/dict_propagation.cpp)
