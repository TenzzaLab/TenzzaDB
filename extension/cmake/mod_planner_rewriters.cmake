# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for pure planner AST rewriters and validators
# (FD-strip, CASE enum, cond-CASE, composite COUNT(DISTINCT), string/interval validators).

list(
  APPEND
  EXTENSION_SOURCES
  src/planner/fd_strip_and_rewriters.cpp
  src/planner/dict_peel_and_weighted_plan.cpp)
