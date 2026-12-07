# SPDX-License-Identifier: Apache-2.0
# Modular physical execution runtime translation units.
list(APPEND EXTENSION_SOURCES
    src/runtime/exec_core.cpp
    src/runtime/exec_filter_scan.cpp
    src/runtime/exec_grouped_agg.cpp
    src/runtime/exec_topn_window.cpp
    src/runtime/exec_join_stage.cpp
    src/runtime/exec_join_stage_b.cpp
    src/runtime/exec_join_stage_c.cpp
    src/runtime/exec_string_paths.cpp
    src/runtime/exec_resident_loader.cpp
    src/runtime/exec_result_emit.cpp
    src/runtime/exec_dispatch.cpp
)
