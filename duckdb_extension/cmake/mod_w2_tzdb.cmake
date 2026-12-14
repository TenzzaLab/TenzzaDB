# SPDX-License-Identifier: Apache-2.0
# Modular build drop-in for `.tzdb` columnar container, O_DIRECT/io_uring reader,
# parallel GPU writer & atomic append, and DuckDB SQL table functions.
if(NOT _TQEX_MOD_W2_TZDB_INCLUDED)
  set(_TQEX_MOD_W2_TZDB_INCLUDED ON)
  list(APPEND EXTENSION_SOURCES
      src/storage/tzdb_store.cpp
      src/storage/tzdb_cpu_exec.cpp
      src/storage/tzdb_json_codec.cpp
      src/storage/tzdb_json_rewrite.cpp
      src/storage/tzdb_table_function.cpp
      src/runtime/tcr_tzdb_resident_scan.cpp)
endif()
