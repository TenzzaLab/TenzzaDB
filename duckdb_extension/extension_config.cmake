duckdb_extension_load(tqex_planner
    SOURCE_DIR ${CMAKE_CURRENT_LIST_DIR}
    INCLUDE_DIR ${CMAKE_CURRENT_LIST_DIR}/src/include
)

duckdb_extension_load(tpch)
