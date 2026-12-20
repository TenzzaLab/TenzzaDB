# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for universal extended GPU expression & string operators
# (`expr_program_lowerer_ext.cpp` + `expr_eval_ext.cpp`, strict -std=c++11).

list(
  APPEND
  EXTENSION_SOURCES
  src/planner/expr_program_lowerer_ext.cpp
  src/executor/expr_eval_ext.cpp)
