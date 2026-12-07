# SPDX-License-Identifier: Apache-2.0
# Modular native planner translation units replacing src/tqex/native_plan.cpp.

list(REMOVE_ITEM EXTENSION_SOURCES src/tqex/native_plan.cpp)
list(APPEND EXTENSION_SOURCES
  src/planner/native_plan_context.cpp
  src/planner/native_plan_string.cpp
  src/planner/native_plan_scan_filter.cpp
  src/planner/native_plan_expr.cpp
  src/planner/native_plan_agg_a.cpp
  src/planner/native_plan_agg_b.cpp
  src/planner/native_plan_join.cpp
  src/planner/native_plan_stage_join.cpp
  src/planner/native_plan_stage_revenue.cpp
  src/planner/native_plan_stage_seven_key.cpp
  src/planner/native_plan_stage_multijoin.cpp
  src/planner/native_plan_stage_semi_nested.cpp
  src/planner/native_plan_stage_semi_mark.cpp
  src/planner/native_plan_stage_extrema.cpp
  src/planner/native_plan_stage_anti_avg.cpp
  src/planner/native_plan_stage_avg_having.cpp
  src/planner/native_plan_stage_correlated.cpp
  src/planner/native_plan_validator.cpp
)
