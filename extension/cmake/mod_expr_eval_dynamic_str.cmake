# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for dynamic GPU scalar string, temporal, and math
# evaluators (`expr_eval_dynamic_str.cpp`, strict -std=c++11).

list(
  APPEND
  EXTENSION_SOURCES
  src/executor/expr_eval_dynamic_str.cpp
  src/executor/expr_eval_scalar_ext.cpp)
