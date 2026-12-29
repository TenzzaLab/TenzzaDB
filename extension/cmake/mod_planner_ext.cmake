# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for extended planner admission & pattern recognition
# (`fragment_pushdown_ext.cpp`, strict -std=c++11).
# Registered into EXTENSION_SOURCES so it is compiled into both
# `${EXTENSION_NAME}` (linked by `tenzza_fragment_pushdown_test` and
# `tenzza_fragment_tpch_ops_test`) and `${TARGET_NAME}_loadable_extension`.

list(
  APPEND
  EXTENSION_SOURCES
  src/planner/expr_ast_analysis.cpp
  src/planner/extended_op_classifiers.cpp
  src/planner/fragment_pushdown_ext.cpp
  src/planner/group_cap_plan.cpp)
